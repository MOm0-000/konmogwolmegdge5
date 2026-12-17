"""TransH (Wang et al., AAAI 2014), standalone PyTorch link prediction.
Paper pp.1114-1116: orthogonal projection, squared L2, Eqs. (1)-(4), SGD,
unif/bern and 500 training traversals. Full global soft constraints in Eq. (4).
Paper leaves mini-batch allocation unspecified: use B/N of full penalty
so batch objectives add up to the dataset objective at fixed parameters.
Other unspecified choices: unit-normalized uniform initialization, epsilon
1e-5, seed 42, validation every 100, train-only negative rejection, optimistic
ties, choose best Raw validation MR. No TransE inheritance, no OpenKE.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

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
    declared = None
    with path.open(encoding='utf-8') as f:
        for line in f:
            cols = line.split()
            if not cols:
                continue
            if len(cols) == 1:
                if declared is not None or triples:
                    raise ValueError(f'{path}: invalid count header')
                declared = int(cols[0])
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
    if declared is not None and declared != len(triples):
        raise ValueError(f'{path}: count header {declared} != {len(triples)}')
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
        if min(len(self.train), len(self.valid), len(self.test)) == 0:
            raise ValueError('train/valid/test must be non-empty')
        # Filtered 评估：排除训练、验证和测试集中其他已知正确答案。
        self.heads, self.tails = defaultdict(set), defaultdict(set)
        for h, r, t in torch.cat((self.train, self.valid, self.test)).tolist():
            self.heads[r, t].add(h)
            self.tails[h, r].add(t)
        # Bernoulli 负采样的概率仅从训练集计算，避免使用测试信息。
        h_sets, t_sets = defaultdict(set), defaultdict(set)
        counts = [0] * self.rel_num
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


class TransH(nn.Module):
    def __init__(self, ent_num, rel_num, dim=50):
        super().__init__()
        self.dim, self.norm = dim, 2
        # Paper does not specify initialization; use uniform + unit initialization
        # as a documented choice. Dense SGD permits the global Eq. (4) gradient.
        self.ent_embeddings = nn.Embedding(ent_num, dim)
        self.rel_embeddings = nn.Embedding(rel_num, dim)
        self.norm_embeddings = nn.Embedding(rel_num, dim)
        with torch.no_grad():
            for table in (self.ent_embeddings, self.rel_embeddings, self.norm_embeddings):
                nn.init.uniform_(table.weight, -6 / dim**.5, 6 / dim**.5)
                table.weight.copy_(F.normalize(table.weight, p=2, dim=-1))

    @staticmethod
    def project(e, w):
        return e - (e * w).sum(dim=-1, keepdim=True) * w

    def forward(self, triples):
        h, r, t = triples.unbind(dim=-1)
        w, d = self.norm_embeddings(r), self.rel_embeddings(r)
        hp = self.project(self.ent_embeddings(h), w)
        tp = self.project(self.ent_embeddings(t), w)
        return (hp + d - tp).square().sum(dim=-1)

    def all_entities(self):
        return self.ent_embeddings.weight

    def relation_space(self, r, entities):
        return self.project(entities, self.norm_embeddings.weight[r]), self.rel_embeddings.weight[r]

    def regularization(self, eps):
        # Eq. (4) sums over ALL entities and ALL relations, not touched rows.
        e = self.ent_embeddings.weight
        w, d = self.norm_embeddings.weight, self.rel_embeddings.weight
        scale = F.relu(e.square().sum(-1) - 1).sum()
        ortho = F.relu((w*d).sum(-1).square() / d.square().sum(-1).clamp_min(1e-12) - eps**2).sum()
        return scale + ortho

    @torch.no_grad()
    def normalize_normals(self):
        w = self.norm_embeddings.weight
        w.copy_(F.normalize(w, p=2, dim=-1))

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
    # 论文未指定已知事实过滤细节；仅过滤训练集，8次重采样仍失败则跳过。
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
    # 按关系分组，每种关系只计算一次候选实体表示。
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
                if not torch.isfinite(scores).all():
                    raise RuntimeError('Non-finite scores during evaluation')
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


def report_test(model, data, args, device, reference):
    result = evaluate(model, data.test, data, device, args.eval_batch_size)
    print_metrics(result, f'Test {args.dataset} ({len(data.test)} triples; head + tail)', True)
    hit, mr = metrics(result['Raw'])
    hit_ref, mr_ref = reference
    print(f'  Raw reference targets: Hits@10 > {hit_ref*.8:.4f}, Mean Rank < {mr_ref/.8:.2f}')
    print(f'  Raw targets reached: Hits@10={hit > hit_ref*.8}, Mean Rank={mr < mr_ref/.8}')
    if args.dataset == 'FB15k' and data.nn_test is not None and len(data.nn_test):
        index = {tuple(row): i for i, row in enumerate(data.test.tolist())}
        rows = data.nn_test.tolist()
        if not all(tuple(row) in index for row in rows):
            raise ValueError('n-n.txt 与 test.txt ID 不一致')
        ids = [index[tuple(row)] for row in rows]
        print_metrics({key: value[ids] for key, value in result.items()},
                      f'FB15k n-to-n ({len(ids)} triples)', True)


def save_checkpoint(path, model, config, epoch, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': config, 'state_dict': model.state_dict(), 'epoch': epoch,
                'train_args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, path)
    print(f'  Best checkpoint saved: {path}', flush=True)


def restore_checkpoint(path, model, config, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved['config'] != config:
        raise ValueError(f'Checkpoint config differs: {saved["config"]}')
    model.load_state_dict(saved['state_dict'])
    print(f'Loaded best checkpoint: epoch={saved["epoch"]}', flush=True)
    return saved

# Paper pp.1115-1116: (dim, lr, margin, C, batch size, epochs).
PRESETS = {('WN18', 'unif'): (50, .01, 1., .25, 75, 500),
           ('FB15k', 'unif'): (50, .005, .5, .015625, 1200, 500),
           ('WN18', 'bern'): (50, .01, 1., .25, 1200, 500),
           ('FB15k', 'bern'): (100, .005, .25, 1., 4800, 500)}
REFERENCE = {('WN18', 'unif'): (.75, 318), ('FB15k', 'unif'): (.42, 211),
             ('WN18', 'bern'): (.730, 400.8), ('FB15k', 'bern'): (.457, 212)}
VERSION = 'independent_transh_v1'


def parse_args():
    parser = argparse.ArgumentParser(description='TransH (AAAI 2014)')
    parser.add_argument('--dataset', choices=('WN18', 'FB15k'), default='WN18')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--dim', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--margin', type=float)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--negative', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--config-only', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--valid-only', action='store_true')
    parser.add_argument('--sampling', choices=('unif', 'bern'), default='unif')
    parser.add_argument('--constraint-weight', type=float)
    parser.add_argument('--epsilon', type=float, default=1e-5)
    parser.add_argument('--valid-every', type=int, default=100)
    args = parser.parse_args()
    for key, value in zip(('dim', 'lr', 'margin', 'constraint_weight', 'batch_size', 'epochs'),
                          PRESETS[args.dataset, args.sampling]):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.constraint_weight < 0 or args.epsilon < 0:
        parser.error('C and epsilon must be nonnegative')
    if min(args.dim, args.batch_size, args.epochs, args.negative, args.valid_every,
           args.log_every, args.eval_batch_size) <= 0 or min(args.lr, args.margin) <= 0:
        parser.error('训练参数必须为正数')
    return args


def train_transh(model, data, args, device, checkpoint, config):
    train = data.train.to(device)
    p_head = (data.p_head if args.sampling == 'bern' else torch.full_like(data.p_head, .5)).to(device)
    known_keys = triple_keys(train, data.ent_num, data.rel_num).unique(sorted=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    best = (float('inf'), float('inf'))
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        total_loss = torch.zeros((), device=device)
        count = 0
        for idx in torch.randperm(len(train), device=device).split(args.batch_size):
            model.normalize_normals()  # constraint (3), before every mini-batch
            pos = train[idx].repeat_interleave(args.negative, dim=0)
            neg, mask = sample_negatives(pos, data, p_head, known_keys)
            pos, neg = pos[mask], neg[mask]
            optimizer.zero_grad(set_to_none=True)
            ranking = F.relu(args.margin + model(pos) - model(neg)).sum()
            # Eq. (4) is a dataset-wide SUM. Allocate the global regularizer
            # by B/N so the mini-batch objectives sum to Eq. (4) at fixed
            # parameters over one traversal. Paper does not give this detail.
            loss = ranking + args.constraint_weight * (len(idx)/len(train)) * model.regularization(args.epsilon)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()
            count += len(pos)
        model.normalize_normals()  # consistent unit normals for validation
        if epoch % args.log_every == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:04d}/{args.epochs:04d} | loss={total_loss.item()/max(count,1):.6f} | '
                  f'time={perf_counter()-started:.2f}s', flush=True)
        if epoch % args.valid_every == 0 or epoch == args.epochs:
            result = evaluate(model, data.valid, data, device, args.eval_batch_size)
            print_metrics(result, f'Validation epoch={epoch} ({len(data.valid)} triples)')
            hit, mr = metrics(result['Raw'])
            if (mr, -hit) < best:
                best = (mr, -hit)
                save_checkpoint(checkpoint, model, config, epoch, args)
    restore_checkpoint(checkpoint, model, config, device)


def main():
    args = parse_args()
    print(f'Model: TransH | dataset={args.dataset} | device={args.device} | dim={args.dim} | '
          f'norm=L2^2 | sampling={args.sampling} | margin={args.margin} | SGD lr={args.lr} | '
          f'seed={args.seed} | batch={args.batch_size} | epochs={args.epochs} | negative={args.negative} | C={args.constraint_weight}')
    print(f'Validation every={args.valid_every} | log every={args.log_every} | early stopping=off | '
          f'epsilon={args.epsilon} | global Eq.(4), batch fraction B/N')
    if args.config_only:
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = KGData(args.data_dir / args.dataset)
    model = TransH(data.ent_num, data.rel_num, args.dim).to(device)
    config = {'version': VERSION, 'model': 'TransH', 'dataset': args.dataset, 'dim': args.dim,
              'norm': 2, 'sampling': args.sampling, 'ent_num': data.ent_num, 'rel_num': data.rel_num}
    checkpoint = args.checkpoint or Path('checkpoints_paper') / VERSION / f'TransH_{args.dataset}_{args.sampling}_d{args.dim}.pt'
    if args.eval_only:
        restore_checkpoint(checkpoint, model, config, device)
    else:
        train_transh(model, data, args, device, checkpoint, config)
    if args.valid_only:
        print_metrics(evaluate(model, data.valid, data, device, args.eval_batch_size), 'Best validation')
    else:
        report_test(model, data, args, device, REFERENCE[args.dataset, args.sampling])


if __name__ == '__main__':
    main()
