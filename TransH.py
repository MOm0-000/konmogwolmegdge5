"""TransH (Wang et al., AAAI 2014)：关系超平面、公式(4)软约束。"""
import torch
from torch.nn import functional as F
from TransE import TransE, embedding, touched_entities, run


class TransH(TransE):
    def __init__(self, ent_num, rel_num, dim=50, norm=2):
        super().__init__(ent_num, rel_num, dim, norm)
        self.norm_embeddings = embedding(rel_num, dim, unit=True)

    @staticmethod
    def project(e, w):
        return e - (e * w).sum(dim=-1, keepdim=True) * w

    def score(self, residual):
        # 原论文采用平方 L2（与 L2 的排名相同，但训练梯度不同）。
        return residual.square().sum(dim=-1) if self.norm == 2 else residual.abs().sum(dim=-1)

    def distance(self, h_idx, r_idx, t_idx):
        w = self.norm_embeddings(r_idx)
        h = self.project(self.entity(h_idx), w)
        t = self.project(self.entity(t_idx), w)
        # d_r 不做硬投影，利用软约束使其近似正交于 w_r。
        return self.score(h + self.rel_embeddings(r_idx) - t)

    def relation_space(self, r, entities):
        w = self.norm_embeddings.weight[r]
        return self.project(entities, w), self.rel_embeddings.weight[r]

    def regularization(self, triples, eps):
        # 公式(4)：在当前 mini-batch 访问的唯一实体/关系上近似全局软约束。
        e = self.entity(touched_entities(triples))
        ids = triples[:, 1].unique()
        w, d = self.norm_embeddings(ids), self.rel_embeddings(ids)
        scale = F.relu(e.square().sum(dim=-1) - 1).sum()
        ortho = F.relu((w*d).sum(dim=-1).square() / d.square().sum(dim=-1).clamp_min(1e-12) - eps**2).sum()
        return scale + ortho

    @torch.no_grad()
    def constrain(self, triples):
        # 仅法向量硬归一化；实体范数由软约束控制。
        ids = triples[:, 1].unique()
        w = self.norm_embeddings.weight
        w[ids] = F.normalize(w[ids], p=2, dim=-1)


if __name__ == '__main__':
    run(TransH)
