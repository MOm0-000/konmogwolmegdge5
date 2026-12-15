"""TransR (Lin et al., AAAI 2015)：TransE 初始化、关系映射、范数约束。"""
import torch
from torch import nn
from TransE import TransE, unit_ball, touched_entities, run


class TransR(TransE):
    def __init__(self, ent_num, rel_num, dim=50, norm=1):
        super().__init__(ent_num, rel_num, dim, norm)
        # 论文 WN18/FB15k 均采用 k=d=50；每个关系拥有独立投影矩阵。
        self.transfer = nn.Embedding(rel_num, dim * dim, sparse=True)
        with torch.no_grad():
            self.transfer.weight.copy_(torch.eye(dim).reshape(1, -1).expand(rel_num, -1))

    @torch.no_grad()
    def load_pretrained(self, path, config, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        meta = saved['config']
        expected = {'version': 'paper_v2', 'model': 'TransE', 'dataset': config['dataset'],
                    'dim': self.dim, 'ent_num': self.ent_num, 'rel_num': self.rel_num}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'TransE 预训练权重不匹配：{meta}')
        for name in ('ent_embeddings', 'rel_embeddings'):
            getattr(self, name).weight.copy_(unit_ball(saved['state_dict'][name+'.weight']))

    def score(self, residual):
        # 原文公式使用平方 L2；链接预测实验实际采用 L1。
        return residual.square().sum(dim=-1) if self.norm == 2 else residual.abs().sum(dim=-1)

    def distance(self, h_idx, r_idx, t_idx):
        matrix = self.transfer(r_idx).reshape(-1, self.dim, self.dim)
        h, t = self.entity(h_idx), self.entity(t_idx)
        # 通过单位球裁剪投影后的向量，训练和评估保持一致。
        projected = unit_ball(torch.bmm(torch.stack((h, t), dim=1), matrix))
        h_r, t_r = projected.unbind(dim=1)
        return self.score(h_r + self.rel_embeddings(r_idx) - t_r)

    def relation_space(self, r, entities):
        matrix = self.transfer.weight[r].reshape(self.dim, self.dim)
        return unit_ball(entities @ matrix), self.rel_embeddings.weight[r]

    @torch.no_grad()
    def constrain(self, triples):
        # 实体和关系直接做参数级单位球投影，不强制范数等于 1。
        for table, ids in ((self.ent_embeddings, touched_entities(triples)),
                           (self.rel_embeddings, triples[:, 1].unique())):
            table.weight[ids] = unit_ball(table.weight[ids])


if __name__ == '__main__':
    run(TransR)
