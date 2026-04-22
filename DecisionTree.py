# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 16:46:03 2026

@author: emcca
@Collaborators: Claude
"""

"""
Decision Tree Classifier
========================
Builds and prints a decision tree from a training data file.

Usage:
    python decision_tree.py <training_file.in>

Training File Format:
    Line 1:   Number of attributes (integer)
    Lines 2..N+1: AttributeName val1 val2 ... OR AttributeName continuous
    Line N+2: Ans label1 label2 ...
    Remaining: training tuples (attr values followed by class label)
"""



"""
=========


TA!!! 


=========
Claude put together this helpful script to loop through all the .in files
in one go, hope it saves you a little time.
import subprocess, glob, os

for f in sorted(glob.glob("*.in")):
    print(f"\n{'='*40}\n FILE: {f}\n{'='*40}")
    result = subprocess.run(["python", "DecisionTree.py", f], capture_output=True, text=True)
    print(result.stdout if result.stdout else "(no output)")
    if result.stderr:
        print("ERRORS:", result.stderr)
        
        Have a nice day :)
"""
import sys
import math
from collections import Counter


# ---------------------------------------------------------------------------
# Entropy / Information-Gain helpers
# ---------------------------------------------------------------------------

def entropy(labels):
    """Shannon entropy of a label list."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def info_gain_categorical(data, labels, attr_idx):
    """Information gain for a categorical attribute."""
    n = len(labels)
    base = entropy(labels)
    values = set(row[attr_idx] for row in data)
    weighted = 0.0
    for v in values:
        subset = [labels[i] for i, row in enumerate(data) if row[attr_idx] == v]
        weighted += (len(subset) / n) * entropy(subset)
    return base - weighted


def info_gain_continuous(data, labels, attr_idx, threshold):
    """Information gain for a continuous attribute split at *threshold*."""
    n = len(labels)
    base = entropy(labels)
    left  = [labels[i] for i, row in enumerate(data) if float(row[attr_idx]) <= threshold]
    right = [labels[i] for i, row in enumerate(data) if float(row[attr_idx]) >  threshold]
    weighted = (len(left) / n) * entropy(left) + (len(right) / n) * entropy(right)
    return base - weighted


def best_continuous_split(data, labels, attr_idx):
    """
    Find the midpoint threshold that maximises information gain.
    Returns (best_gain, best_threshold).
    """
    distinct = sorted(set(float(row[attr_idx]) for row in data))
    if len(distinct) < 2:
        return -1.0, None                   # can't split
    midpoints = [(distinct[i] + distinct[i + 1]) / 2.0 for i in range(len(distinct) - 1)]
    best_gain, best_thresh = -1.0, None
    for mid in midpoints:
        gain = info_gain_continuous(data, labels, attr_idx, mid)
        if gain > best_gain:
            best_gain, best_thresh = gain, mid
    return best_gain, best_thresh


# ---------------------------------------------------------------------------
# Tree-building / printing (recursive)
# ---------------------------------------------------------------------------

def majority_label(labels):
    return Counter(labels).most_common(1)[0][0]


def build_and_print(data, labels, available_attrs, attr_names, attr_values, indent):
    """
    Recursively determine the best split and print the tree to stdout.

    Parameters
    ----------
    data            : list of rows (each row is a list of string attribute values)
    labels          : list of class labels (strings)
    available_attrs : list of attribute indices still available for splitting
    attr_names      : list of all attribute names (indexed by original position)
    attr_values     : list of value-sets or 'continuous' (indexed by original position)
    indent          : current indentation level (0 = root)
    """
    pad = "    " * indent

    # --- Base cases ---
    if len(set(labels)) == 1:
        print(pad + labels[0])
        return

    if not available_attrs:
        print(pad + majority_label(labels))
        return

    if len(data) == 0:
        return                              # should not happen, but be safe

    # --- Choose the best attribute to split on ---
    best_gain      = -1.0
    best_attr      = None
    best_threshold = None           # only used for continuous attrs

    for attr_idx in available_attrs:
        is_cont = attr_values[attr_idx] == 'continuous'
        if is_cont:
            gain, thresh = best_continuous_split(data, labels, attr_idx)
            if gain > best_gain:
                best_gain, best_attr, best_threshold = gain, attr_idx, thresh
        else:
            gain = info_gain_categorical(data, labels, attr_idx)
            if gain > best_gain:
                best_gain, best_attr, best_threshold = gain, attr_idx, None

    # If no gain is achievable, output majority label
    if best_attr is None or best_gain <= 0.0:
        print(pad + majority_label(labels))
        return

    remaining = [a for a in available_attrs if a != best_attr]
    is_cont   = attr_values[best_attr] == 'continuous'

    # --- Continuous attribute: binary split ---
    if is_cont:
        # Format threshold: remove trailing zeros but keep enough precision
        thresh_str = f"{best_threshold:g}"

        # <= branch
        left_mask  = [float(row[best_attr]) <= best_threshold for row in data]
        left_data   = [row for row, m in zip(data,   left_mask) if m]
        left_labels = [lbl for lbl, m in zip(labels, left_mask) if m]

        print(f"{pad}{attr_names[best_attr]}<={thresh_str}:")
        if left_data:
            build_and_print(left_data, left_labels, remaining,
                            attr_names, attr_values, indent + 1)
        else:
            print(pad + "    " + majority_label(labels))

        # > branch
        right_data   = [row for row, m in zip(data,   left_mask) if not m]
        right_labels = [lbl for lbl, m in zip(labels, left_mask) if not m]

        print(f"{pad}{attr_names[best_attr]}>{thresh_str}:")
        if right_data:
            build_and_print(right_data, right_labels, remaining,
                            attr_names, attr_values, indent + 1)
        else:
            print(pad + "    " + majority_label(labels))

    # --- Categorical attribute: one branch per value ---
    else:
        for val in attr_values[best_attr]:
            subset_data   = [row for row in data   if row[best_attr]   == val]
            subset_labels = [lbl for row, lbl in zip(data, labels) if row[best_attr] == val]

            print(f"{pad}{attr_names[best_attr]}={val}:")
            if subset_data:
                build_and_print(subset_data, subset_labels, remaining,
                                attr_names, attr_values, indent + 1)
            else:
                # No training examples reach this branch → use parent majority
                print(pad + "    " + majority_label(labels))


# ---------------------------------------------------------------------------
# File parser
# ---------------------------------------------------------------------------

def parse_training_file(filename):
    """
    Returns
    -------
    attr_names  : list[str]
    attr_values : list[list[str] | 'continuous']
    data        : list[list[str]]   – one row per training example
    labels      : list[str]
    """
    with open(filename, 'r') as fh:
        raw_lines = fh.readlines()

    # Strip blanks / comments and collapse whitespace
    lines = [line.strip() for line in raw_lines if line.strip()]

    idx = 0
    num_attrs = int(lines[idx]); idx += 1

    attr_names  = []
    attr_values = []

    for _ in range(num_attrs):
        parts = lines[idx].split(); idx += 1
        name = parts[0]
        attr_names.append(name)
        if len(parts) >= 2 and parts[1].lower() == 'continuous':
            attr_values.append('continuous')
        else:
            attr_values.append(parts[1:])   # list of categorical values

    # "Ans" line – we read but do not need the label list
    idx += 1                                # skip the Ans line

    data, labels = [], []
    while idx < len(lines):
        parts = lines[idx].split(); idx += 1
        if len(parts) != num_attrs + 1:
            # Malformed line – skip gracefully
            continue
        data.append(parts[:num_attrs])
        labels.append(parts[num_attrs])

    return attr_names, attr_values, data, labels


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python DecisionTree.py <training_file>", file=sys.stderr)
        sys.exit(1)

    filename = sys.argv[1]

    try:
        attr_names, attr_values, data, labels = parse_training_file(filename)
    except FileNotFoundError:
        print(f"Error: file '{filename}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error parsing '{filename}': {exc}", file=sys.stderr)
        sys.exit(1)

    available_attrs = list(range(len(attr_names)))
    build_and_print(data, labels, available_attrs, attr_names, attr_values, indent=0)


if __name__ == '__main__':
    main()
