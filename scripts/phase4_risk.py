"""Phase 4 reference calculations. No training, target fitting or remote access."""
from math import floor, isfinite, log1p
from statistics import mean, pstdev


def tolerance(count):
    if not isfinite(count) or count < 0:
        raise ValueError("Expected a finite nonnegative count")
    return max(5.0, 0.20 * count)


def entropy_score(count, old_score):
    """Reconstruct from the frozen Phase 3 export, including its +1 term."""
    if old_score < 0 or not isfinite(old_score):
        raise ValueError("Invalid entropy")
    return old_score * (count + 1) / tolerance(count)


def direction(count, reference):
    tolerance(count)
    limit = tolerance(reference)
    if count - reference >= limit:
        return 'over'
    if reference - count >= limit:
        return 'under'
    return 'acceptable'


def features(count, old_score, diffuse, distance):
    if not (0 <= diffuse <= 1 and isfinite(distance) and distance >= 0):
        raise ValueError("Invalid features")
    return (log1p(count), log1p(entropy_score(count, old_score)), diffuse, log1p(distance))


class DirectionalRisk:
    """Fit only to group-out-of-fold source predictions, one row per image.

    A row is (opaque_id, predicted_count, reference_count, feature_tuple).
    Query feature tuple must have the same definition and order.
    """
    def __init__(self, rows, neighbors=256, prior_mass=32):
        rows = sorted(rows, key=lambda row: row[0])
        if (not rows or len({r[0] for r in rows}) != len(rows)
                or not isinstance(neighbors, int) or not 1 <= neighbors <= len(rows)
                or not isfinite(prior_mass) or prior_mass < 0):
            raise ValueError("Invalid source bank or smoothing parameters")
        self.k, self.mass = neighbors, prior_mass
        self.dim = len(rows[0][3])
        if not self.dim or any(len(r[3]) != self.dim or not all(map(isfinite,r[3])) for r in rows):
            raise ValueError("Invalid source features")
        cols = list(zip(*(r[3] for r in rows)))
        self.center = [mean(c) for c in cols]
        self.scale = [pstdev(c) for c in cols]
        self.bank = []
        for _, count, y, f in rows:
            tolerance(y)
            if y != floor(y):
                raise ValueError("Expected integer reference")
            self.bank.append((self.transform(f), (y-count)/tolerance(count)))

    def transform(self, f):
        if len(f) != self.dim or not all(map(isfinite,f)):
            raise ValueError("Invalid query features")
        return tuple((x-m)/s for x,m,s in zip(f,self.center,self.scale) if s > 0)

    def predict(self, count, f):
        """Return model-based risks, without claiming target calibration."""
        t, z = tolerance(count), self.transform(f)
        distances = [sum((a-b)**2 for a,b in zip(z,w)) for w,_ in self.bank]
        local = set(sorted(range(len(self.bank)), key=distances.__getitem__)[:self.k])
        probs = dict(over=0., under=0., acceptable=0.)
        for i, (_, residual) in enumerate(self.bank):
            y = max(0, floor(count + t*residual + 0.5))
            probs[direction(count, y)] += (int(i in local)+self.mass/len(self.bank))/(self.k+self.mass)
        return probs
