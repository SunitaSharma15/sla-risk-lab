"""Reproducible training experiment. Run with Python 3.12."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             f1_score, confusion_matrix, silhouette_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent
SEED = 42
NUM = ['queue', 'agents', 'deadline_hours', 'weekend']
FEATURES = NUM + ['category']
TARGET = 'breach'


def generate(n=3000):
    """Simulate tickets in creation order. Labels are known only after resolution."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range('2025-01-01', periods=n, freq='2h')
    weekend = (dates.dayofweek >= 5).astype(int)
    agents = rng.integers(4, 16, n) - 2 * weekend
    queue = rng.poisson(rng.uniform(4, 42, n))
    cat = rng.choice(['Access', 'Network', 'Application'], n)
    deadline = rng.choice([4, 8, 24], n, p=[.17, .38, .45])
    hours = (1 + .82 * queue / agents + 2 * (cat == 'Network')
             + .7 * (cat == 'Application') + .8 * weekend) * rng.lognormal(0, .46, n)
    frame = pd.DataFrame(dict(created=dates, category=cat, queue=queue, agents=agents,
                              weekend=weekend, deadline_hours=deadline,
                              breach=(hours > deadline).astype(int)))
    frame.loc[rng.random(n) < .04, 'queue'] = np.nan
    return frame


def split(frame):
    """Reserve the latest 20% for a single final evaluation."""
    ordered = frame.sort_values('created')
    if set(ordered[TARGET].unique()) != {0, 1}:
        raise ValueError('Both binary labels are required')
    a, b = int(.6 * len(ordered)), int(.8 * len(ordered))
    parts = ordered.iloc[:a], ordered.iloc[a:b], ordered.iloc[b:]
    return tuple((part[FEATURES], part[TARGET]) for part in parts)


def preprocess():
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), NUM),
        ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['category'])
    ])


def models():
    return {
        'Prevalence baseline': DummyClassifier(strategy='prior'),
        'Logistic regression': LogisticRegression(max_iter=500),
        'Random forest': RandomForestClassifier(n_estimators=120, min_samples_leaf=6, random_state=SEED),
        'Deep MLP': MLPClassifier(hidden_layer_sizes=(32,16,8), activation='relu',
                                  early_stopping=True, max_iter=300, random_state=SEED)
    }


def metrics(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(AP=average_precision_score(y, scores), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), F1=f1_score(y,pred,zero_division=0),
                TN=tn, FP=fp, FN=fn, TP=tp)


def compare(train, valid):
    fitted, rows = {}, []
    for name, estimator in models().items():
        pipe = make_pipeline(preprocess(), estimator).fit(*train)
        fitted[name] = pipe
        scores = pipe.predict_proba(valid[0])[:,1]
        rows.append(dict(model=name, **metrics(valid[1], scores, .5)))
    return fitted, pd.DataFrame(rows).sort_values('AP', ascending=False)


def segment(x):
    features = preprocess().fit_transform(x)
    labels = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit_predict(features)
    return x.assign(cluster=labels).groupby('cluster')[NUM].mean(), silhouette_score(features, labels)


def select_threshold(y, scores):
    grid = np.arange(.05, 1, .05)
    return float(max(grid, key=lambda t: f1_score(y, scores >= t, zero_division=0)))


def final_report(fitted, ranking, valid, test):
    name = ranking.iloc[0]['model']
    pipe = fitted[name]
    threshold = select_threshold(valid[1],pipe.predict_proba(valid[0])[:,1])
    scores = pipe.predict_proba(test[0])[:,1]
    return pd.DataFrame([dict(model=name, threshold=threshold, **metrics(test[1],scores,threshold))])


if __name__ == '__main__':
    frame = generate()
    frame.to_csv(ROOT/'data/tickets.csv', index=False)
    train, valid, test = split(frame)
    clusters, sil = segment(train[0])
    clusters.to_csv(ROOT/'results/segments.csv')
    print('Silhouette', round(sil,3))
    fitted, ranking = compare(train, valid)
    report = final_report(fitted, ranking, valid, test)
    for name, table in [('validation',ranking), ('holdout',report)]:
        print(table.round(3).to_string(index=False))
        table.to_csv(ROOT/f'results/{name}.csv',index=False)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.1), layout='constrained')
    bars = ax.barh(ranking.model, ranking.AP, color=['#087E79', '#315785', '#315785', '#97A7BA'], height=.62)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt='%.3f', padding=5)
    ax.set_xlim(0, 1)
    ax.set_title('Average precision on 600 validation tickets', loc='left', weight='bold', pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    fig.savefig(ROOT/'results/comparison.png', dpi=155)
    plt.close(fig)
