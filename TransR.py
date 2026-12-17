"""TransR -- independent PyTorch reproduction of Lin et al., AAAI 2015.

Priority: paper > authors' public C++ > explicitly stated implementation choices.
Paper: Eq. (7), (8), (10), Link Prediction p.4; L1, SGD, 50 dimensions,
500 full traversals; WN18 lr=.001, margin=4, B=1440; FB15k margin=1, B=4800.
Source for details absent from paper:
https://github.com/Mrlyk423/KG2E/blob/master/TransR/Train_TransR.cpp
(blob 3d79044bd4a493295407525252f3b5b9391713ba)
- Frozen batch-start parameters for scores/gradients, ordered per-example
  updates to live parameters, constraint correction after EACH example.
- norm(a,A): ordered column sweeps, update A first then a using new A.
- Reject known training facts while keeping the initially sampled side.
- Double precision, like C++.
Differences deliberately retained/fixed:
- Full shuffled traversal, paper batch sizes/epochs override C++ defaults.
- Do not constrain entity_tmp[k] (k is the batch loop counter, NOT an entity ID).
- The paper requires raw entity/relation norms <=1: enforce at initialization
  and on visited rows, including after projection repair if needed.
- No global projection solver: as in C++, repair only visited (entity,relation)
  pairs, not every possible pair simultaneously. No forward normalization.
- Filtered counts computed from ranks, not the C++ uninitialized counters.
- Ties resolved by increasing entity ID (paper does not specify tie order).
- Unspecified seed=42, one negative, validation every 100, best raw MR saved.
- Internal TransE follows its own 2013 Algorithm 1, with 50D for TransR.
  Pretraining settings (B=128, validation every 20, patience=15) are choices,
  not reported by the TransR paper. An explicit old TransE checkpoint is valid.
- CPU TorchScript for order-dependent training; --device controls evaluation
  and internal TransE pretraining. No external model imports or KGE libraries.
"""
import argparse
import math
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


class TransEInitializer(nn.Module):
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

    @torch.no_grad()
    def constrain(self, triples):
        # 在 SGD 更新后将被更新的实体参数投影到单位球面。
        # 未访问的行自初始化起保持单位范数；等价于下一批前归一化全部实体。
        ids = touched_entities(triples)
        weight = self.ent_embeddings.weight
        weight[ids] = F.normalize(weight[ids], p=2, dim=-1)
        # 关系向量只在初始化时归一化，训练时不限制范数。


@torch.jit.script
def clamp_row(x: torch.Tensor) -> None:
    """Paper norm <= 1; C++ norm(vector)."""
    n = float(torch.linalg.vector_norm(x).item())
    if not math.isfinite(n):
        raise RuntimeError('Non-finite embedding')
    if n > 1.0:
        x.div_(n)


@torch.jit.script
def repair_projection(e: torch.Tensor, m: torch.Tensor, lr: float) -> int:
    """C++ norm(a,A), ordered output-coordinate updates, no joint gradient step.

    For a fixed column j, all input-coordinate updates are independent, so
    vectorize only that inner loop. The next column sees the updated entity.
    C++ computes tmp=2*dot(e,m[:,j]), then updates matrix first, entity second.
    A tiny tolerance is used only for floating-point roundoff.
    """
    steps = 0
    for sweep in range(10000):
        p = torch.mv(m.t(), e)
        n2 = float(torch.dot(p, p).item())
        if not math.isfinite(n2):
            raise RuntimeError('Non-finite projected embedding')
        if n2 <= 1.0 + 1e-12:
            return steps
        for j in range(m.size(1)):
            col = m[:, j]
            c = 2.0 * lr * float(torch.dot(col, e).item())
            col.add_(e, alpha=-c)
            e.add_(col, alpha=-c)  # intentionally uses the UPDATED column
        # Raw-space paper constraint; shrink only if actually outside the ball.
        clamp_row(e)
        steps += 1
    raise RuntimeError('Projection norm repair failed to converge')


@torch.jit.script
def accumulate_example(e: torch.Tensor, r: torch.Tensor, m: torch.Tensor,
                       h: int, t: int, rel: int, diff: torch.Tensor,
                       grad: torch.Tensor, ent_grad: torch.Tensor, step: float) -> None:
    """One signed SGD contribution from the BATCH-START snapshot.
    grad = d score / d(hM+r-tM); step=-lr for positive, +lr for negative.
    """
    m[rel].addr_(diff, grad, alpha=step)
    e[h].add_(ent_grad, alpha=step)
    e[t].add_(ent_grad, alpha=-step)
    r[rel].add_(grad, alpha=step)


@torch.jit.script
def ordered_sgd(e: torch.Tensor, r: torch.Tensor, m: torch.Tensor,
                pos: torch.Tensor, neg: torch.Tensor, lr: float,
                margin: float, norm: int) -> tuple[float, int]:
    """Author's train_kb/gradient/norm order; all input tensors are on CPU.

    Vectorize the READ-ONLY score and gradient preparation from the frozen
    batch-start state, then apply the updates to LIVE parameters in original
    sample order. This is not optimizer.step() followed by batch constraints.
    """
    h, rel, t = pos[:, 0], pos[:, 1], pos[:, 2]
    hn, tn = neg[:, 0], neg[:, 2]
    # Advanced indexing copies the required snapshot rows. No alias with live
    # parameters. Snapshot is unchanged throughout the ordered loop below.
    mat = m.index_select(0, rel)
    rel0 = r.index_select(0, rel)
    h0, t0 = e.index_select(0, h), e.index_select(0, t)
    hn0, tn0 = e.index_select(0, hn), e.index_select(0, tn)
    dp, dn = h0 - t0, hn0 - tn0
    # Match the source's two projections before subtraction.
    pp = -(torch.bmm(t0.unsqueeze(1), mat).squeeze(1) - torch.bmm(h0.unsqueeze(1), mat).squeeze(1) - rel0)
    pn = -(torch.bmm(tn0.unsqueeze(1), mat).squeeze(1) - torch.bmm(hn0.unsqueeze(1), mat).squeeze(1) - rel0)
    if norm == 1:
        sp, sn = pp.abs().sum(1), pn.abs().sum(1)
        # C++ uses x=sign(tM-hM-r), with x=-1 at zero. Equivalent here:
        gp = torch.where(pp >= 0, torch.ones_like(pp), -torch.ones_like(pp))
        gn = torch.where(pn >= 0, torch.ones_like(pn), -torch.ones_like(pn))
    else:
        sp, sn = pp.square().sum(1), pn.square().sum(1)
        gp, gn = 2.0 * pp, 2.0 * pn
    hinge = margin + sp - sn
    ep = torch.bmm(mat, gp.unsqueeze(2)).squeeze(2)
    en = torch.bmm(mat, gn.unsqueeze(2)).squeeze(2)
    if not bool(torch.isfinite(hinge).all()):
        raise RuntimeError('Non-finite ranking loss')
    repairs = 0
    for i in range(pos.size(0)):
        hi, ri, ti = int(h[i].item()), int(rel[i].item()), int(t[i].item())
        nhi, nti = int(hn[i].item()), int(tn[i].item())
        if float(hinge[i].item()) > 0.0:
            accumulate_example(e, r, m, hi, ti, ri, dp[i], gp[i], ep[i], -lr)
            accumulate_example(e, r, m, nhi, nti, ri, dn[i], gn[i], en[i], lr)
        # Even inactive hinge examples are constrained, as in C++.
        corrupt = nhi if nhi != hi else nti
        clamp_row(r[ri])
        clamp_row(e[hi])
        clamp_row(e[ti])
        clamp_row(e[corrupt])
        repairs += repair_projection(e[hi], m[ri], lr)
        repairs += repair_projection(e[ti], m[ri], lr)
        repairs += repair_projection(e[corrupt], m[ri], lr)
        # No entity[k] repair: k is a sample loop index in the original code.
    return float(hinge.clamp_min(0.).sum().item()), repairs


class TransR(nn.Module):
    def __init__(self, ent_num, rel_num, dim=50, norm=1):
        super().__init__()
        self.ent_num, self.rel_num, self.dim, self.norm = ent_num, rel_num, dim, norm
        self.ent_embeddings = embedding(ent_num, dim, unit=True)
        self.rel_embeddings = embedding(rel_num, dim, unit=True)
        # Eq. (7): every relation has its own k x d matrix. The paper's
        # link prediction experiments use k=d, so identity initialization fits.
        self.transfer = nn.Embedding(rel_num, dim * dim, sparse=True)
        with torch.no_grad():
            self.transfer.weight.copy_(torch.eye(dim).reshape(1, -1).expand(rel_num, -1))

    def entity(self, idx):
        return self.ent_embeddings(idx)

    def all_entities(self):
        return self.ent_embeddings.weight

    def forward(self, triples):
        return self.distance(*triples.unbind(dim=-1))

    @torch.no_grad()
    def load_pretrained(self, path, config, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        meta = saved['config']
        expected = {'model': 'TransE', 'dataset': config['dataset'],
                    'dim': self.dim, 'ent_num': self.ent_num, 'rel_num': self.rel_num}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'TransE 预训练权重不匹配: {meta}')
        for name in ('ent_embeddings', 'rel_embeddings'):
            weight = saved['state_dict'][name + '.weight']
            if weight.shape != getattr(self, name).weight.shape or not torch.isfinite(weight).all():
                raise ValueError(f'Invalid TransE embedding: {name}')
            # Initial parameters must satisfy TransR's separate unit-ball bounds.
            getattr(self, name).weight.copy_(unit_ball(weight.to(dtype=getattr(self, name).weight.dtype)))

    def score(self, residual):
        # Eq. (8) is squared L2; page 4 explicitly uses L1 for link prediction.
        return residual.abs().sum(-1) if self.norm == 1 else residual.square().sum(-1)

    def distance(self, h_idx, r_idx, t_idx):
        m = self.transfer(r_idx).reshape(-1, self.dim, self.dim)
        h, t = self.entity(h_idx), self.entity(t_idx)
        h_r, t_r = torch.bmm(torch.stack((h, t), dim=1), m).unbind(1)
        return self.score(h_r + self.rel_embeddings(r_idx) - t_r)

    def relation_space(self, r, entities):
        m = self.transfer.weight[r].reshape(self.dim, self.dim)
        return entities @ m, self.rel_embeddings.weight[r]

    @torch.no_grad()
    def train_batch(self, pos, neg, lr, margin):
        if self.ent_embeddings.weight.device.type != 'cpu':
            raise RuntimeError('Ordered updates must run on CPU')
        return ordered_sgd(self.ent_embeddings.weight, self.rel_embeddings.weight,
                           self.transfer.weight.view(-1, self.dim, self.dim),
                           pos, neg, lr, margin, self.norm)


def triple_keys(triples, ent_num, rel_num):
    h, r, t = triples.unbind(dim=-1)
    return (h * rel_num + r) * ent_num + t


def sample_negatives(batch, data, p_head, known_keys):
    """Choose the side ONCE, then reject known train triples as in C++.

    In a degenerate fully connected side, switch only if that is necessary;
    error if no negative exists on either side. Never use validation/test facts.
    """
    if data.ent_num < 2:
        raise ValueError('Negative sampling requires at least two entities')
    side = torch.rand(len(batch), device=batch.device) < p_head[batch[:, 1]]
    neg = batch.clone()
    pending = torch.arange(len(batch), device=batch.device)
    tries = 0
    while pending.numel():
        rows = batch[pending]
        head = side[pending]
        old = torch.where(head, rows[:, 0], rows[:, 2])
        new = torch.randint(data.ent_num - 1, old.shape, device=batch.device)
        new += (new >= old).long()
        neg[pending, 0] = torch.where(head, new, rows[:, 0])
        neg[pending, 2] = torch.where(head, rows[:, 2], new)
        keys = triple_keys(neg[pending], data.ent_num, data.rel_num)
        idx = torch.searchsorted(known_keys, keys).clamp(max=len(known_keys)-1)
        pending = pending[known_keys[idx] == keys]
        tries += 1
        if tries == 32 and pending.numel():
            # Rare case: determine whether this side has ANY available entity.
            # Build the exact candidate set for unresolved rows from TRAIN only.
            train_set = set(map(tuple, data.train.tolist()))
            for i in pending.tolist():
                h, r, t = batch[i].tolist()
                replace_head = bool(side[i].item())
                for current_side in (replace_head, not replace_head):
                    if current_side:
                        choices = [j for j in range(data.ent_num) if j != h and (j, r, t) not in train_set]
                    else:
                        choices = [j for j in range(data.ent_num) if j != t and (h, r, j) not in train_set]
                    if choices:
                        j = choices[int(torch.randint(len(choices), (1,), device=batch.device).item())]
                        neg[i, 0] = j if current_side else h
                        neg[i, 2] = t if current_side else j
                        break
                else:
                    raise ValueError(f'No negative exists for {(h,r,t)}')
            break
    return neg, torch.ones(len(batch), dtype=torch.bool, device=batch.device)


def ranks(scores, targets):
    # Ascending score; exact ties by ascending entity ID (explicit choice).
    target_score = scores.gather(1, targets[:, None])
    ids = torch.arange(scores.size(1), device=scores.device)
    ahead = (scores < target_score) | ((scores == target_score) & (ids < targets[:, None]))
    return ahead.sum(dim=1) + 1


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

def train_transe(model, data, args, device, checkpoint, config):
    train = data.train.to(device)
    p_head = torch.full((data.rel_num,), .5, device=device)
    known_keys = triple_keys(train, data.ent_num, data.rel_num).unique(sorted=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    best = (float('inf'), float('inf'))
    stale = 0
    # Algorithm 1: the initialized vectors already satisfy the entity constraint;
    # normalization of touched rows after each step is equivalent to normalization
    # of all rows before the next step (plain SGD, no weight decay or momentum).
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        total_loss = torch.zeros((), device=device)
        count = 0
        for idx in torch.randperm(len(train), device=device).split(args.batch_size):
            pos = train[idx].repeat_interleave(args.negative, dim=0)
            neg, mask = sample_negatives(pos, data, p_head, known_keys)
            pos, neg = pos[mask], neg[mask]
            if not len(pos):
                continue
            optimizer.zero_grad(set_to_none=True)
            # Eq. (1) and Algorithm 1: hinge sum, constant-step SGD.
            loss = F.relu(args.margin + model(pos) - model(neg)).sum()
            loss.backward()
            optimizer.step()
            model.constrain(torch.cat((pos, neg), 0))
            total_loss += loss.detach()
            count += len(pos)
        if epoch % args.log_every == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:04d}/{args.epochs:04d} | loss={total_loss.item()/max(count,1):.6f} | '
                  f'time={perf_counter()-started:.2f}s', flush=True)
        if epoch % args.valid_every == 0 or epoch == args.epochs:
            result = evaluate(model, data.valid, data, device, args.eval_batch_size)
            print_metrics(result, f'Validation epoch={epoch} ({len(data.valid)} triples)')
            hit, mr = metrics(result['Raw'])
            stale = 0 if mr < best[0] else stale + 1
            if (mr, -hit) < best:
                best = (mr, -hit)
                save_checkpoint(checkpoint, model, config, epoch, args)
            if args.patience and stale >= args.patience:
                print(f'Early stopping at epoch={epoch}: {stale} validations without Raw MR improvement.', flush=True)
                break
    restore_checkpoint(checkpoint, model, config, device)

PRESETS = {'WN18': (50, .001, 4., 1440, 500), 'FB15k': (50, .001, 1., 4800, 500)}
DEFAULT_SAMPLING = {'WN18': 'bern', 'FB15k': 'unif'}
REFERENCE = {('WN18', 'bern'): (.79, 238), ('FB15k', 'unif'): (.43, 226),
             ('WN18', 'unif'): (.783, 232), ('FB15k', 'bern'): (.482, 198)}
VERSION = 'transr_author_order_v2'

def parse_args():
    parser = argparse.ArgumentParser(description='TransR AAAI 2015 link prediction')
    parser.add_argument('--dataset', choices=PRESETS, default='WN18')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--dim', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--margin', type=float)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--norm', type=int, choices=(1, 2), default=1)
    parser.add_argument('--sampling', choices=('unif', 'bern'))
    parser.add_argument('--negative', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--valid-every', type=int, default=100)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--pretrain', type=Path, help='Optional explicit TransE checkpoint; default trains internally')
    parser.add_argument('--pretrain-epochs', type=int, default=1000)
    parser.add_argument('--pretrain-batch-size', type=int, default=128)
    parser.add_argument('--pretrain-valid-every', type=int, default=20)
    parser.add_argument('--pretrain-patience', type=int, default=15)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--config-only', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--valid-only', action='store_true', help='不评估测试集，用于短程训练验证')
    args = parser.parse_args()
    for key, value in zip(('dim', 'lr', 'margin', 'batch_size', 'epochs'), PRESETS[args.dataset]):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.sampling is None:
        args.sampling = DEFAULT_SAMPLING[args.dataset]
    if min(args.dim, args.batch_size, args.epochs, args.negative, args.valid_every,
           args.log_every, args.eval_batch_size) <= 0 or min(args.lr, args.margin) <= 0:
        parser.error('训练参数必须为正数')
    if min(args.pretrain_epochs, args.pretrain_batch_size, args.pretrain_valid_every) <= 0 or args.pretrain_patience < 0:
        parser.error('Invalid pretraining arguments')
    return args


def main():
    args = parse_args()
    norm_name = 'L1' if args.norm == 1 else 'L2^2'
    print(f'Model: TransR | dataset={args.dataset} | device={args.device} | dim={args.dim} | '
          f'norm={norm_name} | sampling={args.sampling} | margin={args.margin} | SGD lr={args.lr} | '
          f'seed={args.seed} | batch={args.batch_size} | epochs={args.epochs} | negative={args.negative}', flush=True)
    print(f'Validation every={args.valid_every} | log every={args.log_every} | early stopping=off | '
          'constraint=author ordered-column SGD repair | TransR training=CPU float64; evaluation/pretraining=' + args.device, flush=True)
    if args.config_only:
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Ordered CPU updates are small operations; one BLAS thread avoids overhead.
    torch.set_num_threads(1)
    device = torch.device(args.device)
    data = KGData(args.data_dir / args.dataset)
    model = TransR(data.ent_num, data.rel_num, args.dim, args.norm).double()
    config = {'version': VERSION, 'model': 'TransR', 'dataset': args.dataset,
              'dim': args.dim, 'norm': args.norm, 'sampling': args.sampling,
              'ent_num': data.ent_num, 'rel_num': data.rel_num}
    checkpoint = args.checkpoint or (Path('checkpoints_paper') / VERSION /
                                    f'TransR_{args.dataset}_{args.sampling}_d{args.dim}.pt')
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        pretrain = args.pretrain
        if pretrain is None:
            # Standalone pretraining, no import or subprocess of TransE.py.
            # Always generate fresh weights unless the user explicitly supplies a path.
            pretrain = checkpoint.with_name(checkpoint.stem + '_internal_transe.pt')
            pre_args = argparse.Namespace(**vars(args))
            pre_args.lr, pre_args.margin, pre_args.norm = .01, (2. if args.dataset == 'WN18' else 1.), 1
            pre_args.batch_size, pre_args.epochs = args.pretrain_batch_size, args.pretrain_epochs
            pre_args.valid_every, pre_args.patience = args.pretrain_valid_every, args.pretrain_patience
            pre_args.negative, pre_args.sampling = 1, 'unif'
            pre_config = dict(config, model='TransE', version='transr_author_order_internal_transe_v2', norm=1, sampling='unif')
            torch.manual_seed(args.seed)
            initializer = TransEInitializer(data.ent_num, data.rel_num, args.dim, 1).to(device)
            print(f'Internal TransE pretraining | dim={args.dim} | lr={pre_args.lr} | margin={pre_args.margin} | '
                  f'batch={pre_args.batch_size} | epochs={pre_args.epochs} | patience={pre_args.patience}', flush=True)
            train_transe(initializer, data, pre_args, device, pretrain, pre_config)
            del initializer
        elif not pretrain.is_file():
            raise FileNotFoundError(pretrain)
        # Reset sampling RNG so fresh pretraining and explicit checkpoint runs are comparable.
        torch.manual_seed(args.seed)
        model.load_pretrained(pretrain, config, torch.device('cpu'))
        print(f'Loaded TransE pretraining: {pretrain}', flush=True)
        # Initial validation is a diagnostic, not a candidate for the final model.
        initial = evaluate(model.to(device), data.valid, data, device, args.eval_batch_size)
        print_metrics(initial, 'Validation epoch=0 (TransE initialization)')
        model.cpu()
        train = data.train
        p_head = data.p_head if args.sampling == 'bern' else torch.full_like(data.p_head, .5)
        known_keys = triple_keys(train, data.ent_num, data.rel_num).unique(sorted=True)
        best = (float('inf'), float('inf'))
        for epoch in range(1, args.epochs + 1):
            started = perf_counter()
            model.train()
            total_loss = 0.0
            count = 0
            repairs = 0
            # Paper: all training triples once per round, not C++ sampling with replacement.
            for idx in torch.randperm(len(train)).split(args.batch_size):
                pos = train[idx].repeat_interleave(args.negative, dim=0)
                neg, _ = sample_negatives(pos, data, p_head, known_keys)
                batch_loss, steps = model.train_batch(pos, neg, args.lr, args.margin)
                total_loss += batch_loss
                repairs += steps
                count += len(pos)
            if epoch % args.log_every == 0 or epoch == args.epochs:
                value = total_loss / max(count, 1)
                print(f'Epoch {epoch:04d}/{args.epochs:04d} | loss={value:.6f} | '
                      f'constraint steps={repairs} | time={perf_counter()-started:.2f}s', flush=True)
            if epoch % args.valid_every == 0 or epoch == args.epochs:
                print(f'Validating epoch={epoch} ({len(data.valid)} triples)...', flush=True)
                result = evaluate(model.to(device), data.valid, data, device, args.eval_batch_size)
                model.cpu()
                print_metrics(result, f'Validation epoch={epoch} ({len(data.valid)} triples)')
                hit, mr = metrics(result['Raw'])
                # Paper selects configuration by validation MR. Checkpoint
                # selection during the run is our explicit implementation choice.
                score = (mr, -hit)
                if score < best:
                    best = score
                    torch.save({'config': config, 'state_dict': model.state_dict(),
                                'epoch': epoch, 'train_args': {key: str(value) if isinstance(value, Path) else value
                                                             for key, value in vars(args).items()}}, checkpoint)
                    print(f'  Best checkpoint saved: {checkpoint}', flush=True)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved['config'] != config:
        raise ValueError(f'Checkpoint config differs: {saved["config"]}')
    model.to(device)
    model.load_state_dict(saved['state_dict'])
    print(f'\nLoaded best checkpoint: epoch={saved["epoch"]}')
    if args.valid_only:
        print_metrics(evaluate(model, data.valid, data, device, args.eval_batch_size), 'Best validation')
        return
    result = evaluate(model, data.test, data, device, args.eval_batch_size)
    print_metrics(result, f'Test {args.dataset} ({len(data.test)} triples; head + tail)', True)
    hit_ref, mr_ref = REFERENCE[args.dataset, args.sampling]
    hit, mr = metrics(result['Raw'])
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


if __name__ == '__main__':
    main()
