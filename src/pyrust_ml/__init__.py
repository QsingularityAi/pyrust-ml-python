"""PyRust ML for native Apple Silicon Python."""

from .backend import metal_available as metal_available
from .cluster import DBSCAN, AgglomerativeClustering, KMeans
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

__version__ = "0.2.3"
__all__ = [
    "DBSCAN",
    "PCA",
    "AgglomerativeClustering",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GaussianNB",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KMeans",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "LinearRegression",
    "LinearSVC",
    "LogisticRegression",
    "NearestCentroid",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "StandardScaler",
]
