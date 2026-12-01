"""Plain-English command parser -> task list. Patterns live in assets/brain.json (shared with the web app)."""
import json, os, re

B = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'brain.json')))
OFF_RE = re.compile(r'\b(turn|switch)\s+(it|the \w+|the \w+ \w+)?\s*off\b')
ON_RE = re.compile(r'\b(turn|switch)\s+(it|the \w+|the \w+ \w+)?\s*on\b')


def split(text):
    t = ' ' + text.lower().strip() + ' '
    for w in sorted(B['order_words'], key=len, reverse=True):
        t = t.replace(w if not w.isalpha() else f' {w} ', ' | ')
    return [c.strip() for c in t.split('|') if c.strip()]


def clause_tasks(c):
    out = []
    if not (OFF_RE.search(c) or re.search(r'\bstop\b', c)):
        for name, m in B['macros'].items():
            if any(p in c for p in m['match']): return list(m['tasks'])
    if OFF_RE.search(c): c = OFF_RE.sub(' turn off ', c)
    if ON_RE.search(c): c = ON_RE.sub(' turn on ', c)
    hits = []
    for name, pats in B['tasks'].items():
        for p in pats:
            i = c.find(p)
            if i >= 0: hits.append((i, name)); break
    if any(n == 'stove_off' for _, n in hits): hits = [h for h in hits if h[1] != 'stove_on']
    if any(n == 'lid_on' for _, n in hits) and 'off' not in c: hits = [h for h in hits if h[1] != 'lid_off']
    if any(n == 'lid_off' for _, n in hits): hits = [h for h in hits if h[1] != 'lid_on']
    for _, n in sorted(hits): out.append(n)
    return out


def parse(text, lid_on=True, stove_on=False, auto_lid=True):
    """Returns (tasks, reply). Inserts lid_off before stir/salt when the pot is covered, unless auto_lid=False (the
    hub holds the lid up itself while it stirs or salts)."""
    tasks = []
    for c in split(text): tasks += clause_tasks(c)
    plan, lid = [], lid_on
    for t in tasks:
        if t in B['needs_lid_off'] and lid and auto_lid: plan.append('lid_off'); lid = False
        if t == 'lid_off' and not lid: continue
        if t == 'lid_on' and lid: continue
        if t == 'lid_off': lid = False
        if t == 'lid_on': lid = True
        if t == 'stove_on' and stove_on: continue
        if t == 'stove_off' and not stove_on and 'stove_on' not in plan: continue
        if t == 'stove_on': stove_on = True
        if t == 'stove_off': stove_on = False
        plan.append(t)
    if not tasks:
        return [], "I didn't catch a task. I can: " + ', '.join(B['describe'].values()) + ', or "make soup".'
    if not plan:
        return [], 'Already done.'
    return plan, 'OK: ' + ', then '.join(B['describe'][t] for t in plan) + '.'


if __name__ == '__main__':
    import sys
    for s in sys.argv[1:] or ['stir the pot', 'take the lid off then add salt', 'turn the stove off', 'make soup', 'cover it and turn off the heat', 'dance']:
        print(repr(s), '->', parse(s))
