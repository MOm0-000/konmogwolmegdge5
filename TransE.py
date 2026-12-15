"""知识图谱补全实验：TransE，以及三个模型共用的数据、训练和评估流程。"""
import argparse
import random
import subprocess
import sys
from time import perf_counter
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def read_mapping(path):
    mapping = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            cols = line.split()
            if not cols or len(cols) == 1:  # 兼容可选的数量表头
                continue
            name, idx = cols
            mapping[name] = int(idx)
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError(f'{path}: ID 必须从 0 连续编号')
    return mapping


def read_triples(path, entities, relations, numeric=False):
    triples = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            cols = line.split()
            if not cols or len(cols) == 1:
                continue
            # 仓库文件顺序 h, t, r；程序内部统一为 h, r, t。
            h, t, r = cols
            if numeric:
                h, r, t = int(h), int(r), int(t)
                if not (0 <= h < len(entities) and 0 <= t < len(entities)
                        and 0 <= r < len(relations)):
                    raise ValueError(f'{path}: ID 越界')
            else:
                h, r, t = entities[h], relations[r], entities[t]
            triples.append((h, r, t))
    return torch.tensor(triples, dtype=torch.long).reshape(-1, 3)


class KGData:
    def __init__(self, path):
        path = Path(path)
        self.entities = read_mapping(path / 'entity2id.txt')
        self.relations = read_mapping(path / 'relation2id.txt')
        self.ent_num, self.rel_num = len(self.entities), len(self.relations)
        for split in ('train', 'valid', 'test'):
            setattr(self, split, read_triples(path / f'{split}.txt',
                                              self.entities, self.relations))
        # Filtered 评估：排除训练、验证和测试集中其他已知正确答案。
        self.heads, self.tails = defaultdict(set), defaultdict(set)
        for h, r, t in torch.cat((self.train, self.valid, self.test)).tolist():
            self.heads[r, t].add(h)
            self.tails[h, r].add(t)
        # Bernoulli 负采样的概率仅从训练集计算，避免使用测试信息。
        h_sets, t_sets = defaultdict(set), defaultdict(set)
        counts = torch.zeros(self.rel_num)
        for h, r, t in self.train.tolist():
            h_sets[r].add(h)
            t_sets[r].add(t)
            counts[r] += 1
        self.p_head = torch.full((self.rel_num,), 0.5)
        for r in h_sets:
            tph = counts[r] / len(h_sets[r])
            hpt = counts[r] / len(t_sets[r])
            self.p_head[r] = tph / (tph + hpt)
        nn_path = path / 'n-n.txt'
        self.nn_test = (read_triples(nn_path, self.entities, self.relations, True)
                        if nn_path.exists() else None)
        print(f'Dataset: {path.name} | entities={self.ent_num}, relations={self.rel_num}, '
              f'train={len(self.train)}, valid={len(self.valid)}, test={len(self.test)}')


def embedding(n, d, unit=False):
    # TransE Algorithm 1: U(-6/sqrt(d), 6/sqrt(d)); sparse SGD 仅更新访问的行。
    layer = nn.Embedding(n, d, sparse=True)
    nn.init.uniform_(layer.weight, -6 / d**0.5, 6 / d**0.5)
    if unit:
        with torch.no_grad():
            layer.weight.copy_(F.normalize(layer.weight, p=2, dim=-1))
    return layer


def unit_ball(x):
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(1.)


def touched_entities(triples):
    return triples[:, (0, 2)].reshape(-1).unique()


class TransE(nn.Module):
    def __init__(self, ent_num, rel_num, dim=20, norm=1):
        super().__init__()
        self.ent_num, self.rel_num, self.dim, self.norm = ent_num, rel_num, dim, norm
        self.ent_embeddings = embedding(ent_num, dim, unit=True)
        self.rel_embeddings = embedding(rel_num, dim, unit=True)

    def entity(self, idx):
        return self.ent_embeddings(idx)

    def all_entities(self):
        return self.ent_embeddings.weight

    def score(self, residual):
        return residual.norm(p=self.norm, dim=-1)

    def distance(self, h_idx, r_idx, t_idx):
        return self.score(self.entity(h_idx) + self.rel_embeddings(r_idx) - self.entity(t_idx))

    def forward(self, triples):
        return self.distance(*triples.unbind(dim=-1))

    def relation_space(self, r, entities):
        return entities, self.rel_embeddings.weight[r]

    def regularization(self, triples, eps):
        return self.ent_embeddings.weight.new_zeros(())

    @torch.no_grad()
    def constrain(self, triples):
        # 在 SGD 更新后将被更新的实体参数投影到单位球面。
        # 未访问的行自初始化起保持单位范数；等价于下一批前归一化全部实体。
        ids = touched_entities(triples)
        weight = self.ent_embeddings.weight
        weight[ids] = F.normalize(weight[ids], p=2, dim=-1)
        # 关系向量只在初始化时归一化，训练时不限制范数。


def negative_sample(batch, ent_num, p_head):
    """随机替换头或尾；替换值与原实体不同。p_head 可为 unif 或 bern。"""
    if ent_num < 2:
        raise ValueError('负采样至少需要两个实体')
    neg = batch.clone()
    replace_head = torch.rand(len(batch), device=batch.device) < p_head[batch[:, 1]]
    old = torch.where(replace_head, batch[:, 0], batch[:, 2])
    new = torch.randint(ent_num - 1, old.shape, device=batch.device)
    new += (new >= old).long()
    neg[:, 0] = torch.where(replace_head, new, batch[:, 0])
    neg[:, 2] = torch.where(replace_head, batch[:, 2], new)
    return neg


def triple_keys(triples, ent_num, rel_num):
    h, r, t = triples.unbind(dim=-1)
    return (h * rel_num + r) * ent_num + t


def sample_negatives(batch, data, p_head, known_keys):
    # 使用训练集已知事实筛掉假负例。极密集关系中无可用负例时跳过该项。
    neg = negative_sample(batch, data.ent_num, p_head)
    def is_known(x):
        keys = triple_keys(x, data.ent_num, data.rel_num)
        pos = torch.searchsorted(known_keys, keys).clamp(max=len(known_keys)-1)
        return known_keys[pos] == keys
    bad = is_known(neg)
    for _ in range(8):
        if not bad.any():
            break
        neg[bad] = negative_sample(batch[bad], data.ent_num, p_head)
        bad = is_known(neg)
    return neg, ~bad


def ranks(scores, targets):
    # 排名从 1 开始；同分取最优名次（距离越小越好）。
    target_score = scores.gather(1, targets[:, None])
    return (scores < target_score).sum(dim=1) + 1


@torch.no_grad()
def evaluate(model, triples, data, device, batch_size=128):
    """穷举全部实体，分别预测头和尾，计算 Raw/Filtered 排名。"""
    model.eval()
    entities = model.all_entities()
    result = {key: torch.empty((len(triples), 2), dtype=torch.long)
              for key in ('Raw', 'Filtered')}
    # 按关系分组：TransH/TransR 每种关系只需投影一次所有候选实体。
    groups = defaultdict(list)
    for i, r in enumerate(triples[:, 1].tolist()):
        groups[r].append(i)
    for r, indices in groups.items():
        candidates, relation = model.relation_space(r, entities)
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            rows = triples[ids]
            h, _, t = rows.to(device).unbind(dim=1)
            for col, (query, target) in enumerate(((candidates[t] - relation, h),
                                                   (candidates[h] + relation, t))):
                scores = torch.cdist(query.contiguous(), candidates.contiguous(), p=model.norm,
                                     compute_mode='donot_use_mm_for_euclid_dist')
                result['Raw'][ids, col] = ranks(scores, target).cpu()
                # 保留当前正确实体，排除其他已知正确答案。
                rr, cc = [], []
                for i, (hi, ri, ti) in enumerate(rows.tolist()):
                    other = (data.heads.get((ri, ti), ()) if col == 0
                             else data.tails.get((hi, ri), ()))
                    actual = hi if col == 0 else ti
                    for e in other:
                        if e != actual:
                            rr.append(i)
                            cc.append(e)
                if rr:
                    scores[rr, cc] = float('inf')
                result['Filtered'][ids, col] = ranks(scores, target).cpu()
    return result


def metrics(rank):
    rank = rank.float()
    return (rank <= 10).float().mean().item(), rank.mean().item()


def print_metrics(result, name, separate=False):
    print(f'\n{name}')
    for protocol, rank in result.items():
        hit, mr = metrics(rank)
        print(f'  {protocol:8s} | Hits@10={hit:.4f} | Mean Rank={mr:.2f}')
        if separate:
            for i, side in enumerate(('Head', 'Tail')):
                hit, mr = metrics(rank[:, i])
                print(f'    {side:4s} | Hits@10={hit:.4f} | Mean Rank={mr:.2f}')


REFERENCE = {
    'TransE': {'wn18': (.75, 263), 'fb15k': (.34, 243)},
    'TransH': {'wn18': (.75, 318), 'fb15k': (.42, 211)},
    'TransR': {'wn18': (.79, 238), 'fb15k': (.43, 226)},
}


# 原论文 Link Prediction 参数。TransE 未报告 batch size，复现采用 1024；
# TransH 的 epsilon 未明确给出，采用 1e-5。两项均可通过 CLI 覆盖。
# (dim, lr, margin, norm, batch_size, epochs, C)
PRESETS = {
    ('TransE', 'WN18', 'unif'): (20, .01, 2., 1, 128, 1000, 0.),
    ('TransE', 'FB15k', 'unif'): (50, .01, 1., 1, 128, 1000, 0.),
    ('TransH', 'WN18', 'unif'): (50, .01, 1., 2, 75, 500, .25),
    ('TransH', 'FB15k', 'unif'): (50, .005, .5, 2, 1200, 500, .015625),
    ('TransH', 'WN18', 'bern'): (50, .01, 1., 2, 1200, 500, .25),
    ('TransH', 'FB15k', 'bern'): (100, .005, .25, 2, 4800, 500, 1.),
    ('TransR', 'WN18', 'unif'): (50, .001, 4., 1, 1440, 500, 0.),
    ('TransR', 'FB15k', 'unif'): (50, .001, 1., 1, 4800, 500, 0.),
    ('TransR', 'WN18', 'bern'): (50, .001, 4., 1, 1440, 500, 0.),
    ('TransR', 'FB15k', 'bern'): (50, .001, 1., 1, 4800, 500, 0.),
}

# 默认负采样对应实验指导书中的原论文参考指标。
DEFAULT_SAMPLING = {
    ('TransE', 'WN18'): 'unif', ('TransE', 'FB15k'): 'unif',
    ('TransH', 'WN18'): 'unif', ('TransH', 'FB15k'): 'unif',
    ('TransR', 'WN18'): 'bern', ('TransR', 'FB15k'): 'unif',
}



def checkpoint_path(name, dataset, sampling, dim):
    # 新配置单独保存，避免自动加载旧 batch size 训练的默认权重。
    return Path('checkpoints_paper') / 'preset_v3' / f'{name}_{dataset}_{sampling}_d{dim}.pt'


def run(model_class):
    name = model_class.__name__
    parser = argparse.ArgumentParser(description=f'{name} link prediction (paper settings)')
    parser.add_argument('--dataset', choices=['WN18', 'FB15k'], default='WN18')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--dim', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--margin', type=float)
    parser.add_argument('--norm', type=int, choices=[1, 2])
    parser.add_argument('--negative', type=int, default=1, help='每个正例的负例数')
    parser.add_argument('--sampling', choices=['unif', 'bern'],
                        help='默认匹配指导书参考指标：TransR/WN18 用 bern，其余 unif')
    parser.add_argument('--constraint-weight', type=float, help='TransH 软约束系数 C')
    parser.add_argument('--epsilon', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--valid-every', type=int, default=100)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--patience', type=int, default=None,
                        help='早停耐心值（验证次数）；TransE 默认 10，其他模型默认 0（关闭）')
    parser.add_argument('--valid-size', type=int, default=0, help='0 表示完整验证集')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--pretrain', type=Path, help='TransR 使用同维度 TransE 的新版 checkpoint')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--config-only', action='store_true', help='仅显示实际配置，不读取数据或训练')
    parser.add_argument('--pretrain-only', action='store_true', help='仅训练 TransE 权重，不进行测试集评估')
    args = parser.parse_args()
    if args.sampling is None:
        args.sampling = DEFAULT_SAMPLING[name, args.dataset]
    if args.patience is None:
        args.patience = 30 if name == 'TransE' else 0
    if args.patience < 0:
        parser.error('patience 不能为负数')
    if args.pretrain_only and (name != 'TransE' or args.eval_only):
        parser.error('--pretrain-only 仅用于 TransE 训练')
    # TransE 的 bern 是额外对照；沿用同数据集的原论文其余超参。
    preset = PRESETS.get((name, args.dataset, args.sampling), PRESETS[(name, args.dataset, 'unif')])
    for key, value in zip(('dim', 'lr', 'margin', 'norm', 'batch_size', 'epochs', 'constraint_weight'), preset):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if min(args.dim, args.epochs, args.batch_size, args.eval_batch_size,
           args.negative, args.valid_every, args.log_every) < 1 or args.valid_size < 0:
        parser.error('维度、轮数、批大小、负例数和间隔必须为正数')
    if args.lr <= 0 or args.margin <= 0 or args.constraint_weight < 0 or args.epsilon < 0:
        parser.error('学习率和 margin 必须为正，约束系数和 epsilon 不得为负')
    norm_name = 'L1' if args.norm == 1 else ('L2' if name == 'TransE' else 'L2^2')
    print(f'Model: {name} | dataset={args.dataset} | device={args.device} | dim={args.dim} | norm={norm_name} | '
          f'sampling={args.sampling} | margin={args.margin} | SGD lr={args.lr} | seed={args.seed} | '
          f'batch={args.batch_size} | epochs={args.epochs} | negative={args.negative} | C={args.constraint_weight}', flush=True)
    print(f'Validation every={args.valid_every} | log every={args.log_every} | '
          f'early stopping={args.patience if args.patience else "off"} | valid size={args.valid_size or "full"}', flush=True)
    if args.config_only:
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = KGData(args.data_dir / args.dataset)
    checkpoint = args.checkpoint or checkpoint_path(name, args.dataset, args.sampling, args.dim)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model = model_class(data.ent_num, data.rel_num, args.dim, args.norm).to(device)
    config = {'version': 'paper_v2', 'model': name, 'dataset': args.dataset,
              'dim': args.dim, 'norm': args.norm, 'sampling': args.sampling,
              'ent_num': data.ent_num, 'rel_num': data.rel_num}
    if not args.eval_only:
        if name == 'TransR':
            pretrain = args.pretrain or checkpoint_path('TransE', args.dataset, 'unif', args.dim)
            if not pretrain.is_file():
                if args.pretrain is not None:
                    parser.error(f'指定的 TransE 预训练权重不存在：{pretrain}')
                print(f'Missing {args.dim}D TransE checkpoint; automatically training it for TransR.', flush=True)
                # WN18 的 TransE 正式实验为 20 维；TransR 必须另用 50 维预训练。
                # 不将 TransR 自己的 margin、学习率或轮数传给 TransE。
                subprocess.run([
                    sys.executable, str(Path(__file__).resolve()),
                    '--dataset', args.dataset, '--data-dir', str(args.data_dir.resolve()),
                    '--dim', str(args.dim), '--sampling', 'unif',
                    '--device', str(device), '--seed', str(args.seed),
                    '--eval-batch-size', str(args.eval_batch_size),
                    '--checkpoint', str(pretrain.resolve()), '--pretrain-only',
                ], check=True)
            model.load_pretrained(pretrain, config, device)
            print(f'Loaded TransE pretraining: {pretrain}', flush=True)
        train = data.train.to(device)
        p_head = (data.p_head if args.sampling == 'bern' else torch.full_like(data.p_head, .5)).to(device)
        known_keys = triple_keys(train, data.ent_num, data.rel_num).unique(sorted=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
        valid = data.valid
        if 0 < args.valid_size < len(valid):
            generator = torch.Generator().manual_seed(args.seed)
            valid = valid[torch.randperm(len(valid), generator=generator)[:args.valid_size]]
        best = (float('-inf'), -1.)
        stale = 0
        for epoch in range(1, args.epochs + 1):
            started = perf_counter()
            model.train()
            total_loss, count = torch.zeros((), device=device), 0
            for idx in torch.randperm(len(train), device=device).split(args.batch_size):
                pos = train[idx].repeat_interleave(args.negative, dim=0)
                neg, mask = sample_negatives(pos, data, p_head, known_keys)
                pos, neg = pos[mask], neg[mask]
                if len(pos) == 0:
                    continue
                both = torch.cat((pos, neg), dim=0)
                optimizer.zero_grad(set_to_none=True)
                # 论文的 mini-batch 梯度为求和；mean 会把 SGD 有效步长除以 batch size。
                ranking_loss = F.relu(args.margin + model(pos) - model(neg)).sum()
                loss = ranking_loss + args.constraint_weight * model.regularization(both, args.epsilon)
                loss.backward()
                optimizer.step()
                model.constrain(both)
                total_loss += loss.detach()
                count += len(pos)
            if epoch % args.log_every == 0 or epoch == args.epochs:
                mean_loss = total_loss.item() / max(count, 1)
                print(f'Epoch {epoch:04d}/{args.epochs:04d} | loss={mean_loss:.6f} | '
                      f'time={perf_counter()-started:.2f}s', flush=True)
            if epoch % args.valid_every == 0 or epoch == args.epochs:
                print(f'Validating epoch={epoch} ({len(valid)} triples)...', flush=True)
                val_result = evaluate(model, valid, data, device, args.eval_batch_size)
                print_metrics(val_result, f'Validation epoch={epoch} ({len(valid)} triples)')
                hit, mr = metrics(val_result['Raw'])
                # TransE/TransR 论文按验证集 Raw Mean Rank 选模型，Hits@10 用作同分判据。
                score = (-mr, hit)
                # 早停只依据 Raw Mean Rank 是否严格下降；Hits@10 仅用于同分选权重。
                stale = 0 if score[0] > best[0] else stale + 1
                if score > best:
                    best = score
                    torch.save({'config': config, 'state_dict': model.state_dict(), 'epoch': epoch}, checkpoint)
                    print(f'  Best checkpoint saved: {checkpoint}', flush=True)
                if args.patience and stale >= args.patience:
                    print(f'Early stopping at epoch={epoch}: no Raw Mean Rank improvement '
                          f'for {stale} validations.', flush=True)
                    break
        if args.pretrain_only:
            print(f'TransE pretraining completed: {checkpoint}', flush=True)
            return
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved['config'] != config:
        raise ValueError(f'Checkpoint config differs: {saved["config"]}')
    model.load_state_dict(saved['state_dict'])
    print(f'\nLoaded best checkpoint: epoch={saved["epoch"]}')
    test_result = evaluate(model, data.test, data, device, args.eval_batch_size)
    print_metrics(test_result, f'Test {args.dataset} ({len(data.test)} triples; head + tail)', True)
    hit_ref, mr_ref = REFERENCE[name][args.dataset.lower()]
    hit, mr = metrics(test_result['Raw'])
    print(f'  Raw reference targets: Hits@10 > {hit_ref*.8:.4f}, Mean Rank < {mr_ref/.8:.2f}')
    print(f'  Raw targets reached: Hits@10={hit > hit_ref*.8}, Mean Rank={mr < mr_ref/.8}')
    if args.dataset == 'FB15k' and data.nn_test is not None and len(data.nn_test):
        test_index = {tuple(row): i for i, row in enumerate(data.test.tolist())}
        nn_rows = data.nn_test.tolist()
        if not all(tuple(row) in test_index for row in nn_rows):
            matched = sum(tuple(row) in test_index for row in nn_rows)
            raise ValueError(f'n-n.txt 与 test.txt 的 ID 不一致：{matched}/{len(nn_rows)} 匹配，请检查数据')
        ids = [test_index[tuple(row)] for row in nn_rows]
        nn_result = {key: value[ids] for key, value in test_result.items()}
        print_metrics(nn_result, f'FB15k n-to-n ({len(nn_rows)} triples)', True)

if __name__ == '__main__':
    run(TransE)
