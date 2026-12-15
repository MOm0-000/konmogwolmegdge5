"""TransR: Lin et al., AAAI 2015, link prediction (PyTorch).

Paper: Eq. (7), (8), (10), page 4 Link Prediction, Tables 2/3.
The paper does not specify the numerical norm-constraint solver. Here we use
learning-rate-sized sequential gradient corrections on violating (entity,
relation) pairs, following the authors' released Train_TransR.cpp idea.
Corrections are performed after each mini-batch SGD update, with simultaneous
updates of e and M from their old values, and repeated checks of sampled pairs.
No normalization of the projected output, penalty coefficient, or forced
rescaling of shared entities to satisfy projected norms is introduced.
"""
import argparse
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from TransE import (KGData, TransE, unit_ball, touched_entities, triple_keys,
                    sample_negatives, evaluate, metrics, print_metrics,
                    checkpoint_path)


# Paper p.4: dim(k=d), learning rate, margin, training batch, epochs.
PRESETS = {'WN18': (50, .001, 4., 1440, 500),
           'FB15k': (50, .001, 1., 4800, 500)}
DEFAULT_SAMPLING = {'WN18': 'bern', 'FB15k': 'unif'}
# Course thresholds match Table 2 bern/WN18 and unif/FB15k.
REFERENCE = {'WN18': (.79, 238), 'FB15k': (.43, 226)}
VERSION = 'transr_paper_constraint_sgd_v1'


@torch.jit.script
def repair_sampled_constraints(entities: torch.Tensor, matrices: torch.Tensor,
                               pair_entities: torch.Tensor, offsets: torch.Tensor,
                               lr: float) -> int:
    """CPU tensor solver on compact, independent copies of touched parameters.

    For p=eM and ||p||^2 > 1, the original released code takes gradient steps
    on ||p||^2 with the SGD learning rate (lambda=1). We calculate both
    gradients at the same current point, using row-vector notation:
        e <- e - 2 lr M p^T (written as row vector)
        M <- M - 2 lr e^T p
    Pairs sharing parameters are corrected sequentially, not averaged.
    The outer pass rechecks pairs affected by subsequent corrections.
    The 1e-6 squared-norm tolerance and failure limits are numerical safeguards,
    not model hyperparameters. No fallback shrinking is used.
    """
    corrections = 0
    for sweep in range(100):
        changed = False
        for j in range(matrices.size(0)):
            start = int(offsets[j].item())
            end = int(offsets[j + 1].item())
            ids = pair_entities[start:end]
            m = matrices[j]
            # Bulk check, then process only violations sequentially.
            projected = entities.index_select(0, ids).mm(m)
            squared = projected.square().sum(1)
            if not bool(torch.isfinite(squared).all()):
                raise RuntimeError('Non-finite projected norm in TransR constraint repair')
            bad = ids[squared > 1.000001]
            for q in range(bad.numel()):
                i = int(bad[q].item())
                e = entities[i]
                converged = False
                for step in range(1000):
                    p = e.unsqueeze(0).mm(m).squeeze(0)
                    n2 = float(p.square().sum().item())
                    if not bool(torch.isfinite(p).all()):
                        raise RuntimeError('Non-finite TransR constraint gradient')
                    if n2 <= 1.000001:
                        converged = True
                        break
                    # Both derivatives use the same pre-update e and M.
                    de = 2.0 * lr * m.mv(p)
                    dm = 2.0 * lr * torch.outer(e, p)
                    e.sub_(de)
                    m.sub_(dm)
                    # Independently enforce the paper's entity-space unit ball.
                    e.div_(e.norm().clamp_min(1.0))
                    corrections += 1
                    changed = True
                if not converged:
                    raise RuntimeError('TransR pair constraint did not converge')
        if not changed:
            return corrections
    raise RuntimeError('TransR sampled constraints did not converge within 100 sweeps')


class TransR(TransE):
    def __init__(self, ent_num, rel_num, dim=50, norm=1):
        super().__init__(ent_num, rel_num, dim, norm)
        # Eq. (7): every relation has its own k x d matrix. The paper's
        # link prediction experiments use k=d, so identity initialization fits.
        self.transfer = nn.Embedding(rel_num, dim * dim, sparse=True)
        with torch.no_grad():
            self.transfer.weight.copy_(torch.eye(dim).reshape(1, -1).expand(rel_num, -1))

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
            getattr(self, name).weight.copy_(unit_ball(weight))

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
    def constrain(self, triples, lr=.001):
        if not triples.numel():
            return 0
        if lr <= 0:
            raise ValueError('Constraint learning rate must be positive')
        ew = self.ent_embeddings.weight
        rw = self.rel_embeddings.weight
        mw = self.transfer.weight
        eids = touched_entities(triples)
        rids = triples[:, 1].unique()
        ew[eids] = unit_ball(ew[eids])
        rw[rids] = unit_ball(rw[rids])
        # Unique sampled (relation, entity) pairs, sorted by relation.
        pairs = torch.cat((triples[:, (1, 0)], triples[:, (1, 2)]), 0)
        keys = (pairs[:, 0] * self.ent_num + pairs[:, 1]).unique(sorted=True)
        ri = torch.searchsorted(rids, keys // self.ent_num)
        ei = torch.searchsorted(eids, keys % self.ent_num)
        counts = torch.bincount(ri, minlength=len(rids))
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).cpu()
        # Keep the SGD model on GPU. Sequential constraint repair runs on small
        # CPU tensors to avoid a CUDA synchronization per violating pair.
        e = ew[eids].detach().cpu().contiguous()
        m = mw[rids].detach().cpu().reshape(-1, self.dim, self.dim).contiguous()
        steps = repair_sampled_constraints(e, m, ei.cpu(), offsets, float(lr))
        if steps:
            ew[eids] = e.to(ew.device)
            mw[rids] = m.reshape(-1, self.dim * self.dim).to(mw.device)
        return steps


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
    parser.add_argument('--pretrain', type=Path)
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
    return args


def main():
    args = parse_args()
    norm_name = 'L1' if args.norm == 1 else 'L2^2'
    print(f'Model: TransR | dataset={args.dataset} | device={args.device} | dim={args.dim} | '
          f'norm={norm_name} | sampling={args.sampling} | margin={args.margin} | SGD lr={args.lr} | '
          f'seed={args.seed} | batch={args.batch_size} | epochs={args.epochs} | negative={args.negative}', flush=True)
    print(f'Validation every={args.valid_every} | log every={args.log_every} | early stopping=off | '
          'constraint=sequential SGD repair', flush=True)
    if args.config_only:
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Small CPU matrix-vector operations in the constraint solver benefit from
    # avoiding BLAS thread startup/coordination overhead.
    torch.set_num_threads(1)
    device = torch.device(args.device)
    data = KGData(args.data_dir / args.dataset)
    model = TransR(data.ent_num, data.rel_num, args.dim, args.norm).to(device)
    config = {'version': VERSION, 'model': 'TransR', 'dataset': args.dataset,
              'dim': args.dim, 'norm': args.norm, 'sampling': args.sampling,
              'ent_num': data.ent_num, 'rel_num': data.rel_num}
    checkpoint = args.checkpoint or (Path('checkpoints_paper') / VERSION /
                                    f'TransR_{args.dataset}_{args.sampling}_d{args.dim}.pt')
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        pretrain = args.pretrain or checkpoint_path('TransE', args.dataset, 'unif', args.dim)
        if not pretrain.is_file():
            if args.pretrain is not None:
                raise FileNotFoundError(pretrain)
            print(f'Missing TransE initialization: {pretrain}; training it first.', flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve().with_name('TransE.py')),
                            '--dataset', args.dataset, '--data-dir', str(args.data_dir.resolve()),
                            '--dim', str(args.dim), '--sampling', 'unif', '--device', str(device),
                            '--seed', str(args.seed), '--checkpoint', str(pretrain.resolve()),
                            '--pretrain-only'], check=True)
        model.load_pretrained(pretrain, config, device)
        print(f'Loaded TransE pretraining: {pretrain}', flush=True)
        # Initial validation is a diagnostic, not a candidate for the final model.
        initial = evaluate(model, data.valid, data, device, args.eval_batch_size)
        print_metrics(initial, 'Validation epoch=0 (TransE initialization)')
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
            repairs = 0
            for idx in torch.randperm(len(train), device=device).split(args.batch_size):
                pos = train[idx].repeat_interleave(args.negative, dim=0)
                neg, mask = sample_negatives(pos, data, p_head, known_keys)
                pos, neg = pos[mask], neg[mask]
                if not len(pos):
                    continue
                optimizer.zero_grad(set_to_none=True)
                # Eq. (10): sum of margin-ranking losses, not batch mean.
                loss = F.relu(model(pos) + args.margin - model(neg)).sum()
                loss.backward()
                optimizer.step()
                repairs += model.constrain(torch.cat((pos, neg), 0), args.lr)
                total_loss += loss.detach()
                count += len(pos)
            if epoch % args.log_every == 0 or epoch == args.epochs:
                value = total_loss.item() / max(count, 1)
                print(f'Epoch {epoch:04d}/{args.epochs:04d} | loss={value:.6f} | '
                      f'constraint steps={repairs} | time={perf_counter()-started:.2f}s', flush=True)
            if epoch % args.valid_every == 0 or epoch == args.epochs:
                print(f'Validating epoch={epoch} ({len(data.valid)} triples)...', flush=True)
                result = evaluate(model, data.valid, data, device, args.eval_batch_size)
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
    model.load_state_dict(saved['state_dict'])
    print(f'\nLoaded best checkpoint: epoch={saved["epoch"]}')
    if args.valid_only:
        print_metrics(evaluate(model, data.valid, data, device, args.eval_batch_size), 'Best validation')
        return
    result = evaluate(model, data.test, data, device, args.eval_batch_size)
    print_metrics(result, f'Test {args.dataset} ({len(data.test)} triples; head + tail)', True)
    hit_ref, mr_ref = REFERENCE[args.dataset]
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
