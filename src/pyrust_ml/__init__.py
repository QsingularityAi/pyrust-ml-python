"""PyRust ML for native Apple Silicon Python."""

from .cluster import AgglomerativeClustering, DBSCAN, KMeans
from .decomposition import PCA
from .ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from .linear_model import LinearRegression, LogisticRegression
from .naive_bayes import GaussianNB
from .neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestCentroid
from .preprocessing import StandardScaler
from .svm import LinearSVC
from .tree import DecisionTreeClassifier, DecisionTreeRegressor

__version__ = "0.1.0"
__all__ = [
    "AgglomerativeClustering",
    "DBSCAN",
    "KMeans",
    "PCA",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "LinearRegression",
    "LogisticRegression",
    "GaussianNB",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "NearestCentroid",
    "StandardScaler",
    "LinearSVC",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
]
