#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stratified sampler for JSON conversations by 'scene'.
- 从不同 scene 分层抽样
- 先采样训练集，再在剩余中采样测试集，保证无重叠
- 目标：train=100, test=1000；若不足自动缩减
用法：
  python stratified_sample.py data.json --train_size 100 --test_size 1000 --seed 42 --out_dir .
"""

import json
import argparse
import random
from collections import defaultdict
from math import floor

def allocate_counts(group_sizes, target_total):
    """
    根据各组大小按比例分配 target_total 的名额（向下取整 + 最大小数法补足），并确保不超过各组可用数量。
    返回 dict: group -> alloc
    """
    total = sum(group_sizes.values())
    if total == 0 or target_total <= 0:
        return {g: 0 for g in group_sizes}

    target_total = min(target_total, total)

    # 初步分配（向下取整）
    raw = {g: group_sizes[g] * target_total / total for g in group_sizes}
    alloc = {g: min(group_sizes[g], floor(raw[g])) for g in group_sizes}

    # 还有多少名额未分配
    remaining = target_total - sum(alloc.values())
    if remaining <= 0:
        return alloc

    # 按“小数部分”从大到小分配剩余名额，但不得超过该组可用容量
    remainders = sorted(group_sizes.keys(), key=lambda g: (raw[g] - floor(raw[g])), reverse=True)
    i = 0
    n = len(remainders)
    while remaining > 0 and n > 0:
        g = remainders[i % n]
        if alloc[g] < group_sizes[g]:
            alloc[g] += 1
            remaining -= 1
        i += 1

    return alloc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input",default='C:\document\mutil-agent\data\ESC\ExTES.json', help="输入 JSON 文件路径（外层为列表）")
    ap.add_argument("--train_size", type=int, default=100, help="训练集目标条数（默认100）")
    ap.add_argument("--test_size", type=int, default=1000, help="测试集目标条数（默认1000）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认42）")
    ap.add_argument("--out_dir", default=".", help="输出目录（默认当前目录）")
    args = ap.parse_args()

    random.seed(args.seed)

    # 读取数据
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list), "输入 JSON 须为列表(list)"

    # 按 scene 分组索引
    by_scene = defaultdict(list)
    for idx, item in enumerate(data):
        scene = item.get("scene", "UNKNOWN")
        by_scene[scene].append(idx)

    # 统计信息
    total = len(data)
    print(f"总样本数: {total}，场景数: {len(by_scene)}")
    for s, idxs in by_scene.items():
        print(f"  - {s}: {len(idxs)}")

    # 先分配/抽取训练集
    train_target = min(args.train_size, total)
    scene_sizes = {s: len(idxs) for s, idxs in by_scene.items()}
    train_alloc = allocate_counts(scene_sizes, train_target)

    train_indices = []
    for s, k in train_alloc.items():
        candidates = by_scene[s][:]
        random.shuffle(candidates)
        train_indices.extend(candidates[:k])

    train_set = set(train_indices)

    # 从剩余样本中分配/抽取测试集
    remaining_by_scene = {}
    for s, idxs in by_scene.items():
        remaining = [i for i in idxs if i not in train_set]
        remaining_by_scene[s] = remaining
    remaining_total = sum(len(v) for v in remaining_by_scene.values())

    test_target = min(args.test_size, remaining_total)
    remaining_sizes = {s: len(idxs) for s, idxs in remaining_by_scene.items()}
    test_alloc = allocate_counts(remaining_sizes, test_target)

    test_indices = []
    for s, k in test_alloc.items():
        candidates = remaining_by_scene[s][:]
        random.shuffle(candidates)
        test_indices.extend(candidates[:k])

    # 生成输出
    train = [data[i] for i in train_indices]
    test = [data[i] for i in test_indices]

    # 保存
    train_path = f"{args.out_dir.rstrip('/')}/train.json"
    test_path = f"{args.out_dir.rstrip('/')}/test.json"
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    # 报告
    def summarize(indices, name):
        cnt = defaultdict(int)
        for i in indices:
            s = data[i].get("scene", "UNKNOWN")
            cnt[s] += 1
        print(f"\n{name} 样本数: {len(indices)}")
        for s in sorted(cnt.keys()):
            print(f"  - {s}: {cnt[s]}")

    summarize(train_indices, "train")
    summarize(test_indices, "test")
    print(f"\n已保存：\n  {train_path}\n  {test_path}")

if __name__ == "__main__":
    main()
