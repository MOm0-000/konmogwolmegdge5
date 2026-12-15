from pathlib import Path
from collections import defaultdict, Counter
import argparse


def load_mapping(path):
    mapping = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                name, idx = line.split()
                mapping[name] = int(idx)
    return mapping


def load_triples(path):
    triples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                h, t, r = line.split()
                triples.append((h, t, r))
    return triples


def generate(data_dir):
    entity2id = load_mapping(data_dir / "entity2id.txt")
    relation2id = load_mapping(data_dir / "relation2id.txt")

    train = load_triples(data_dir / "train.txt")
    valid = load_triples(data_dir / "valid.txt")
    test = load_triples(data_dir / "test.txt")

    # 使用完整数据集统计关系映射类型
    all_triples = set(train + valid + test)

    heads = defaultdict(set)
    tails = defaultdict(set)
    counts = Counter()

    for h, t, r in all_triples:
        heads[r].add(h)
        tails[r].add(t)
        counts[r] += 1

    # 根据 tph 和 hpt 确定关系类型
    relation_types = {}

    for r, count in counts.items():
        tph = count / len(heads[r])
        hpt = count / len(tails[r])

        if tph < 1.5 and hpt < 1.5:
            category = "1-1"
        elif tph >= 1.5 and hpt < 1.5:
            category = "1-n"
        elif tph < 1.5 and hpt >= 1.5:
            category = "n-1"
        else:
            category = "n-n"

        relation_types[r] = category

    # 按照关系类型划分测试集
    groups = {
        "1-1": [],
        "1-n": [],
        "n-1": [],
        "n-n": [],
    }

    encoded_test = []

    for h, t, r in test:
        triple = (
            entity2id[h],
            entity2id[t],
            relation2id[r],
        )

        groups[relation_types[r]].append(triple)
        encoded_test.append(triple)

    # 检查四个子集是否完整覆盖测试集
    merged = [
        triple
        for triples in groups.values()
        for triple in triples
    ]

    if Counter(merged) != Counter(encoded_test):
        raise ValueError("测试集划分错误")

    # 保持原文件格式：首行为数量，后续为 h t r
    for category, triples in groups.items():
        path = data_dir / f"{category}.txt"

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{len(triples)}\n")

            for h, t, r in triples:
                f.write(f"{h} {t} {r}\n")

    # 输出统计结果
    print(f"\nDataset: {data_dir.name}")
    print(f"Train: {len(train)}")
    print(f"Valid: {len(valid)}")
    print(f"Test:  {len(test)}")

    print("\nRelation type statistics:")
    print(f"{'Type':<8}{'Relations':>12}{'Test triples':>16}")

    type_counts = Counter(relation_types.values())

    for category, triples in groups.items():
        print(
            f"{category:<8}"
            f"{type_counts[category]:>12}"
            f"{len(triples):>16}"
        )

    print(f"\nTotal: {len(merged)}")
    print("Verification: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["FB15k", "WN18"],
        default="FB15k",
    )

    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parent / args.dataset
    generate(data_dir)
