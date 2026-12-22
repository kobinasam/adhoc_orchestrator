"""What the orchestrator believes about each teammate.

All learners use the same evidence, noisy pass/fail checks, and differ only in
the prior. `p(worker, skill)` is the believed chance of a correct answer.
"""
import numpy as np

GRID = np.linspace(.025, .975, 20)


class Fixed:
    """Never updates: agent cards, or true skills for the oracle."""

    def __init__(self, table):
        self.table = np.asarray(table)

    def p(self, w, s):
        return self.table[w, s]

    def update(self, w, s, passed):
        pass


class Flat:
    """Independent uniform prior per worker and skill. Assumes nothing, learns slowly."""

    def __init__(self, n_workers, tpr, fpr, n_skills=4):
        self.like = {True: GRID * tpr + (1 - GRID) * fpr}
        self.like[False] = 1 - self.like[True]
        self.post = np.full((n_workers, n_skills, len(GRID)), 1 / len(GRID))

    def p(self, w, s):
        return self.post[w, s] @ GRID

    def update(self, w, s, passed):
        """Returns the evidence, i.e. how well this model predicted the check."""
        joint = self.post[w, s] * self.like[passed]
        self.post[w, s] = joint / joint.sum()
        return joint.sum()


class Library:
    """Posterior over known teammate types. One check on math also informs code."""

    def __init__(self, n_workers, types, tpr, fpr):
        self.types = types
        self.pass_p = types * tpr + (1 - types) * fpr
        self.post = np.full((n_workers, len(types)), 1 / len(types))

    def p(self, w, s):
        return self.post[w] @ self.types[:, s]

    def update(self, w, s, passed):
        joint = self.post[w] * (self.pass_p[:, s] if passed else 1 - self.pass_p[:, s])
        self.post[w] = joint / joint.sum()
        return joint.sum()


class Hybrid:
    """Library plus a 'none of the above' hypothesis backed by the flat model.

    Each worker carries P(novel). It moves by Bayes' rule according to which
    model predicted the checks better.
    """

    def __init__(self, n_workers, types, tpr, fpr, p_novel=.2):
        self.lib = Library(n_workers, types, tpr, fpr)
        self.flat = Flat(n_workers, tpr, fpr, types.shape[1])
        self.novel = np.full(n_workers, p_novel)

    def p(self, w, s):
        return (1 - self.novel[w]) * self.lib.p(w, s) + self.novel[w] * self.flat.p(w, s)

    def update(self, w, s, passed):
        known = (1 - self.novel[w]) * self.lib.update(w, s, passed)
        novel = self.novel[w] * self.flat.update(w, s, passed)
        self.novel[w] = novel / (known + novel)


def make_belief(name, cards, types, costs):
    """Build a belief by name for a team with the given cards."""
    n, tpr, fpr = len(cards), costs.tpr, costs.fpr
    return {"cards": lambda: Fixed(cards),
            "flat": lambda: Flat(n, tpr, fpr),
            "library": lambda: Library(n, types, tpr, fpr),
            "hybrid": lambda: Hybrid(n, types, tpr, fpr)}[name]()
