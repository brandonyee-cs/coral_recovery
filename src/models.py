"""
Coral Recovery Prediction - Model Implementations

This module provides machine learning model implementations for coral recovery prediction,
including XGBoost and Neural Network models with a common interface.
"""

import numpy as np
import pandas as pd
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Union
import joblib
import os

# Configure logging first
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# XGBoost imports
try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available. XGBoost models will not work.")

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from sklearn.model_selection import validation_curve
import scipy.stats as stats

# TensorFlow/Keras imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    # Suppress TensorFlow warnings
    tf.get_logger().setLevel("ERROR")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger.warning("TensorFlow not available. Neural Network models will not work.")

from sklearn.preprocessing import StandardScaler


class BaseCoralModel(ABC):
    """
    Abstract base class for coral recovery prediction models.
    Defines the common interface that all models must implement.
    """

    def __init__(self, config: Dict, model_name: str):
        """
        Initialize the base model.

        Args:
            config: Configuration dictionary
            model_name: Name of the model
        """
        self.config = config
        self.model_name = model_name
        self.model = None
        self.is_fitted = False
        self.feature_names = []
        self.feature_importance_ = {}
        self.optimal_threshold = 0.5

        # Set random seeds for reproducibility
        self._set_random_seeds()

        logger.info(f"{self.model_name} model initialized")

    def _set_random_seeds(self):
        """Set random seeds for reproducibility."""
        seeds = self.config.get("random_seeds", {})
        np.random.seed(seeds.get("numpy_seed", 42))
        if TENSORFLOW_AVAILABLE:
            tf.random.set_seed(seeds.get("tensorflow_seed", 42))

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseCoralModel":
        """
        Train the model on the provided data.

        Args:
            X_train: Training features
            y_train: Training targets

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on test data.

        Args:
            X_test: Test features

        Returns:
            Predicted class labels
        """
        pass

    def optimize_threshold(self, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """
        Optimize classification threshold for best F1 score.

        Args:
            X_val: Validation features
            y_val: Validation targets

        Returns:
            Optimal threshold
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before threshold optimization")

        try:
            # Get prediction probabilities
            y_proba = self.predict_proba(X_val)
            if y_proba.ndim == 2:
                y_proba = y_proba[:, 1]

            # Test different thresholds
            thresholds = np.arange(0.1, 0.9, 0.05)
            best_f1 = 0
            best_threshold = 0.5

            for threshold in thresholds:
                y_pred = (y_proba >= threshold).astype(int)
                f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold

            self.optimal_threshold = best_threshold
            logger.info(
                f"Optimal threshold for {self.model_name}: {best_threshold:.3f} (F1: {best_f1:.4f})"
            )
            return best_threshold

        except Exception as e:
            logger.error(f"Error optimizing threshold for {self.model_name}: {e}")
            return 0.5

    @abstractmethod
    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X_test: Test features

        Returns:
            Predicted probabilities
        """
        pass

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.

        Returns:
            Dictionary mapping feature names to importance scores
        """
        pass

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance on test data.

        Args:
            X_test: Test features
            y_test: Test targets

        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")

        logger.info(f"Evaluating {self.model_name} model performance")

        try:
            # Make predictions
            y_pred = self.predict(X_test)
            y_pred_proba = self.predict_proba(X_test)

            # Calculate metrics
            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
                "recall": recall_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
            }

            # Add AUC-ROC if probabilities are available
            if y_pred_proba is not None and len(np.unique(y_test)) == 2:
                if y_pred_proba.ndim == 2:
                    metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba[:, 1])
                else:
                    metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)

            logger.info(
                f"{self.model_name} evaluation complete. Accuracy: {metrics['accuracy']:.4f}"
            )
            return metrics

        except Exception as e:
            logger.error(f"Error evaluating {self.model_name} model: {e}")
            raise

    def cross_validate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Enhanced cross-validation with comprehensive metrics and temporal awareness.

        Args:
            X: Features
            y: Targets

        Returns:
            Dictionary of cross-validation metrics with confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before cross-validation")

        logger.info(f"Performing enhanced cross-validation for {self.model_name}")

        try:
            cv_config = self.config["analysis"]
            cv_folds = cv_config.get("cv_folds", 5)
            cv_random_state = cv_config.get("cv_random_state", 42)

            # For Neural Networks, implement custom cross-validation
            if self.model_name == "Neural Network":
                return self._custom_cross_validate(X, y, cv_folds, cv_random_state)

            # Enhanced cross-validation strategy
            cv_scores = {}
            
            # Check if we should use temporal-aware CV
            use_temporal_cv = self.config.get('data', {}).get('temporal_split', False)
            
            if use_temporal_cv and 'date' in X.columns:
                logger.info("Using temporal-aware cross-validation")
                cv_scores = self._temporal_cross_validate(X, y, cv_folds, cv_random_state)
            else:
                logger.info("Using stratified cross-validation")
                cv_scores = self._stratified_cross_validate(X, y, cv_folds, cv_random_state)
            
            # Add confidence intervals
            cv_scores = self._add_confidence_intervals(cv_scores)
            
            # Log comprehensive results
            self._log_cv_results(cv_scores)
            
            return cv_scores

        except Exception as e:
            logger.error(f"Error in cross-validation for {self.model_name}: {e}")
            raise

    def _stratified_cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                                 cv_folds: int, cv_random_state: int) -> Dict[str, float]:
        """Enhanced stratified cross-validation with multiple metrics."""
        from sklearn.metrics import make_scorer, precision_score, recall_score
        
        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=self.config["analysis"].get("cv_shuffle", True),
            random_state=cv_random_state,
        )

        cv_scores = {}
        
        # Define scoring metrics
        scoring_metrics = {
            'accuracy': 'accuracy',
            'f1_weighted': 'f1_weighted',
            'precision_weighted': make_scorer(precision_score, average='weighted', zero_division=0),
            'recall_weighted': make_scorer(recall_score, average='weighted', zero_division=0)
        }
        
        # Add ROC AUC for binary classification
        if len(np.unique(y)) == 2:
            scoring_metrics['roc_auc'] = 'roc_auc'
        
        # Perform cross-validation for each metric
        for metric_name, scorer in scoring_metrics.items():
            try:
                scores = cross_val_score(self.model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
                cv_scores[f"cv_{metric_name}_mean"] = scores.mean()
                cv_scores[f"cv_{metric_name}_std"] = scores.std()
                cv_scores[f"cv_{metric_name}_scores"] = scores.tolist()  # Individual fold scores
                
                # Add min/max for better understanding of variance
                cv_scores[f"cv_{metric_name}_min"] = scores.min()
                cv_scores[f"cv_{metric_name}_max"] = scores.max()
                
            except Exception as e:
                logger.warning(f"Could not compute {metric_name} in CV: {e}")
                cv_scores[f"cv_{metric_name}_mean"] = 0.0
                cv_scores[f"cv_{metric_name}_std"] = 0.0
        
        return cv_scores
    
    def _temporal_cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                               cv_folds: int, cv_random_state: int) -> Dict[str, float]:
        """Temporal cross-validation that respects time order."""
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        
        logger.info("Implementing temporal cross-validation")
        
        # Use TimeSeriesSplit for temporal data
        cv = TimeSeriesSplit(n_splits=cv_folds)
        
        cv_scores = {
            'cv_accuracy_scores': [],
            'cv_f1_weighted_scores': [],
            'cv_precision_weighted_scores': [],
            'cv_recall_weighted_scores': []
        }
        
        if len(np.unique(y)) == 2:
            cv_scores['cv_roc_auc_scores'] = []
        
        # Remove date column for model training if present
        X_model = X.drop(columns=['date'], errors='ignore')
        
        fold_num = 0
        for train_idx, val_idx in cv.split(X_model):
            fold_num += 1
            logger.debug(f"Processing temporal fold {fold_num}/{cv_folds}")
            
            try:
                X_train_fold, X_val_fold = X_model.iloc[train_idx], X_model.iloc[val_idx]
                y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
                
                # Create a copy of the model for this fold
                fold_model = self._create_fold_model()
                fold_model.fit(X_train_fold, y_train_fold)
                
                # Make predictions
                y_pred = fold_model.predict(X_val_fold)
                y_pred_proba = fold_model.predict_proba(X_val_fold)
                
                # Calculate metrics
                cv_scores['cv_accuracy_scores'].append(accuracy_score(y_val_fold, y_pred))
                cv_scores['cv_f1_weighted_scores'].append(f1_score(y_val_fold, y_pred, average='weighted', zero_division=0))
                cv_scores['cv_precision_weighted_scores'].append(precision_score(y_val_fold, y_pred, average='weighted', zero_division=0))
                cv_scores['cv_recall_weighted_scores'].append(recall_score(y_val_fold, y_pred, average='weighted', zero_division=0))
                
                # ROC AUC for binary classification
                if len(np.unique(y)) == 2 and y_pred_proba is not None:
                    if y_pred_proba.ndim == 2:
                        auc_score = roc_auc_score(y_val_fold, y_pred_proba[:, 1])
                    else:
                        auc_score = roc_auc_score(y_val_fold, y_pred_proba)
                    cv_scores['cv_roc_auc_scores'].append(auc_score)
                
            except Exception as e:
                logger.warning(f"Error in temporal fold {fold_num}: {e}")
                # Add default scores for failed fold
                cv_scores['cv_accuracy_scores'].append(0.0)
                cv_scores['cv_f1_weighted_scores'].append(0.0)
                cv_scores['cv_precision_weighted_scores'].append(0.0)
                cv_scores['cv_recall_weighted_scores'].append(0.0)
                if 'cv_roc_auc_scores' in cv_scores:
                    cv_scores['cv_roc_auc_scores'].append(0.5)
        
        # Calculate statistics for each metric
        final_scores = {}
        for metric_key, scores_list in cv_scores.items():
            if scores_list:  # Only process if we have scores
                metric_name = metric_key.replace('_scores', '')
                scores_array = np.array(scores_list)
                final_scores[f"{metric_name}_mean"] = scores_array.mean()
                final_scores[f"{metric_name}_std"] = scores_array.std()
                final_scores[f"{metric_name}_min"] = scores_array.min()
                final_scores[f"{metric_name}_max"] = scores_array.max()
                final_scores[metric_key] = scores_list
        
        return final_scores
    
    def _create_fold_model(self):
        """Create a new model instance for fold training."""
        if self.model_name == "XGBoost":
            from src.models import CoralXGBoostModel
            return CoralXGBoostModel(self.config)
        else:
            # For other models, return a copy of the current model
            return self.__class__(self.config)
    
    def _add_confidence_intervals(self, cv_scores: Dict[str, float]) -> Dict[str, float]:
        """Add 95% confidence intervals to CV results."""
        import scipy.stats as stats
        
        enhanced_scores = cv_scores.copy()
        
        for key, value in cv_scores.items():
            if key.endswith('_mean') and f"{key.replace('_mean', '_std')}" in cv_scores:
                mean_val = value
                std_val = cv_scores[key.replace('_mean', '_std')]
                
                # Calculate 95% confidence interval
                n_folds = self.config["analysis"].get("cv_folds", 5)
                confidence_level = 0.95
                degrees_freedom = n_folds - 1
                confidence_interval = stats.t.interval(
                    confidence_level, degrees_freedom, 
                    loc=mean_val, scale=std_val/np.sqrt(n_folds)
                )
                
                enhanced_scores[key.replace('_mean', '_ci_lower')] = confidence_interval[0]
                enhanced_scores[key.replace('_mean', '_ci_upper')] = confidence_interval[1]
                enhanced_scores[key.replace('_mean', '_ci_width')] = confidence_interval[1] - confidence_interval[0]
        
        return enhanced_scores
    
    def _log_cv_results(self, cv_scores: Dict[str, float]) -> None:
        """Log comprehensive cross-validation results."""
        logger.info(f"Enhanced cross-validation results for {self.model_name}:")
        
        # Main metrics
        main_metrics = ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted', 'roc_auc']
        
        for metric in main_metrics:
            mean_key = f"cv_{metric}_mean"
            std_key = f"cv_{metric}_std"
            ci_lower_key = f"cv_{metric}_ci_lower"
            ci_upper_key = f"cv_{metric}_ci_upper"
            min_key = f"cv_{metric}_min"
            max_key = f"cv_{metric}_max"
            
            if mean_key in cv_scores:
                mean_val = cv_scores[mean_key]
                std_val = cv_scores.get(std_key, 0.0)
                
                log_msg = f"  {metric.replace('_', ' ').title()}: {mean_val:.4f} ± {std_val:.4f}"
                
                # Add confidence interval if available
                if ci_lower_key in cv_scores and ci_upper_key in cv_scores:
                    ci_lower = cv_scores[ci_lower_key]
                    ci_upper = cv_scores[ci_upper_key]
                    log_msg += f" [95% CI: {ci_lower:.4f}-{ci_upper:.4f}]"
                
                # Add min/max if available
                if min_key in cv_scores and max_key in cv_scores:
                    min_val = cv_scores[min_key]
                    max_val = cv_scores[max_key]
                    log_msg += f" (range: {min_val:.4f}-{max_val:.4f})"
                
                logger.info(log_msg)
        
        # Log stability assessment
        if 'cv_accuracy_std' in cv_scores:
            stability = self._assess_model_stability(cv_scores)
            logger.info(f"  Model Stability: {stability}")
    
    def _assess_model_stability(self, cv_scores: Dict[str, float]) -> str:
        """Assess model stability based on CV variance."""
        accuracy_std = cv_scores.get('cv_accuracy_std', 0.0)
        
        if accuracy_std < 0.01:
            return "Very Stable (low variance)"
        elif accuracy_std < 0.02:
            return "Stable"
        elif accuracy_std < 0.05:
            return "Moderately Stable"
        else:
            return "Unstable (high variance - consider more data or regularization)"

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")

        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            # Save model using joblib for sklearn-compatible models
            if hasattr(self.model, "save_model") and self.model_name == "XGBoost":
                # XGBoost native save
                self.model.save_model(filepath + ".json")
            elif hasattr(self.model, "save") and self.model_name == "Neural Network":
                # Keras model save
                self.model.save(filepath + ".h5")
            else:
                # Generic joblib save
                joblib.dump(self.model, filepath + ".pkl")

            logger.info(f"{self.model_name} model saved to {filepath}")

        except Exception as e:
            logger.error(f"Error saving {self.model_name} model: {e}")
            raise


class CoralXGBoostModel(BaseCoralModel):
    """
    XGBoost implementation for coral recovery prediction.
    """

    def __init__(self, config: Dict):
        """
        Initialize XGBoost model with configuration.

        Args:
            config: Configuration dictionary
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError(
                "XGBoost is not installed. Please install it with: pip install xgboost"
            )

        super().__init__(config, "XGBoost")

        # Get XGBoost-specific configuration
        self.xgb_config = config["models"]["xgboost"]

        # Initialize XGBoost classifier with improved parameters
        self.model = xgb.XGBClassifier(
            n_estimators=self.xgb_config.get("n_estimators", 300),
            max_depth=self.xgb_config.get("max_depth", 8),
            learning_rate=self.xgb_config.get("learning_rate", 0.05),
            subsample=self.xgb_config.get("subsample", 0.85),
            colsample_bytree=self.xgb_config.get("colsample_bytree", 0.85),
            colsample_bylevel=self.xgb_config.get("colsample_bylevel", 0.85),
            reg_alpha=self.xgb_config.get("reg_alpha", 0.1),
            reg_lambda=self.xgb_config.get("reg_lambda", 1.0),
            min_child_weight=self.xgb_config.get("min_child_weight", 3),
            gamma=self.xgb_config.get("gamma", 0.1),
            scale_pos_weight=self.xgb_config.get("scale_pos_weight", 4.5),
            random_state=self.xgb_config.get("random_state", 42),
            objective=self.xgb_config.get("objective", "binary:logistic"),
            eval_metric=self.xgb_config.get("eval_metric", "logloss"),
            # enable_categorical=True,  # Disabled - not supported in current version
            verbosity=0,  # Reduce output verbosity
        )

        logger.info("XGBoost model configured successfully")

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "CoralXGBoostModel":
        """
        Train the XGBoost model.

        Args:
            X_train: Training features
            y_train: Training targets

        Returns:
            Self for method chaining
        """
        logger.info("Training XGBoost model...")

        try:
            # Store feature names
            self.feature_names = X_train.columns.tolist()

            # Handle any remaining NaN values
            X_train_clean = X_train.copy()
            numeric_cols = X_train_clean.select_dtypes(include=[np.number]).columns
            categorical_cols = X_train_clean.select_dtypes(exclude=[np.number]).columns

            # Fill numeric columns with median
            if len(numeric_cols) > 0:
                X_train_clean[numeric_cols] = X_train_clean[numeric_cols].fillna(
                    X_train_clean[numeric_cols].median()
                )

            # Fill categorical columns with mode or 'Unknown'
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    mode_val = X_train_clean[col].mode()
                    fill_val = mode_val[0] if len(mode_val) > 0 else "Unknown"
                    X_train_clean[col] = X_train_clean[col].fillna(fill_val)

            # Train the model
            self.model.fit(X_train_clean, y_train)
            self.is_fitted = True

            # Calculate feature importance
            self._calculate_feature_importance()

            logger.info("XGBoost model training completed successfully")
            return self

        except Exception as e:
            logger.error(f"Error training XGBoost model: {e}")
            raise

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained XGBoost model.

        Args:
            X_test: Test features

        Returns:
            Predicted class labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Get probabilities and apply optimal threshold
            probabilities = self.predict_proba(X_test)
            if probabilities.ndim == 2:
                probabilities = probabilities[:, 1]

            predictions = (probabilities >= self.optimal_threshold).astype(int)
            return predictions

        except Exception as e:
            logger.error(f"Error making predictions with XGBoost model: {e}")
            raise

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using the trained XGBoost model.

        Args:
            X_test: Test features

        Returns:
            Predicted probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Handle any remaining NaN values
            X_test_clean = X_test.copy()
            numeric_cols = X_test_clean.select_dtypes(include=[np.number]).columns
            categorical_cols = X_test_clean.select_dtypes(exclude=[np.number]).columns

            # Fill numeric columns with median
            if len(numeric_cols) > 0:
                X_test_clean[numeric_cols] = X_test_clean[numeric_cols].fillna(
                    X_test_clean[numeric_cols].median()
                )

            # Fill categorical columns with mode or 'Unknown'
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    mode_val = X_test_clean[col].mode()
                    fill_val = mode_val[0] if len(mode_val) > 0 else "Unknown"
                    X_test_clean[col] = X_test_clean[col].fillna(fill_val)

            # Predict probabilities
            probabilities = self.model.predict_proba(X_test_clean)
            return probabilities

        except Exception as e:
            logger.error(f"Error predicting probabilities with XGBoost model: {e}")
            raise

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores from the trained XGBoost model.

        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return self.feature_importance_

    def _calculate_feature_importance(self) -> None:
        """Calculate and store feature importance scores."""
        try:
            # Get feature importance from XGBoost
            importance_scores = self.model.feature_importances_

            # Create feature importance dictionary
            self.feature_importance_ = dict(zip(self.feature_names, importance_scores))

            logger.info("Feature importance calculated for XGBoost model")

        except Exception as e:
            logger.error(f"Error calculating feature importance: {e}")
            raise


class CoralNeuralNetwork(BaseCoralModel):
    """
    Neural Network implementation for coral recovery prediction using TensorFlow/Keras.
    """

    def __init__(self, config: Dict):
        """
        Initialize Neural Network model with configuration.

        Args:
            config: Configuration dictionary
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError(
                "TensorFlow is not installed. Please install it with: pip install tensorflow"
            )

        super().__init__(config, "Neural Network")

        # Get Neural Network-specific configuration
        self.nn_config = config["models"]["neural_network"]

        # Initialize scaler for neural network
        self.scaler = StandardScaler()
        self.input_dim = None

        logger.info("Neural Network model initialized")

    def _build_model(self, input_dim: int):
        """
        Build the neural network architecture.

        Args:
            input_dim: Number of input features

        Returns:
            Compiled Keras model
        """
        try:
            # Get architecture parameters
            hidden_layers = self.nn_config.get("hidden_layers", [256, 128, 64, 32])
            dropout_rate = self.nn_config.get("dropout_rate", 0.4)
            learning_rate = self.nn_config.get("learning_rate", 0.0005)

            # Build improved model with batch normalization
            model = keras.Sequential()

            # Input layer with batch normalization
            model.add(layers.Dense(hidden_layers[0], input_dim=input_dim))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
            model.add(layers.Dropout(dropout_rate))

            # Hidden layers with batch normalization
            for units in hidden_layers[1:]:
                model.add(layers.Dense(units))
                model.add(layers.BatchNormalization())
                model.add(layers.Activation("relu"))
                model.add(layers.Dropout(dropout_rate))

            # Output layer (binary classification)
            model.add(layers.Dense(1, activation="sigmoid"))

            # Compile model with improved optimizer
            optimizer = keras.optimizers.Adam(
                learning_rate=learning_rate, beta_1=0.9, beta_2=0.999, epsilon=1e-7
            )
            model.compile(
                optimizer=optimizer,
                loss="binary_crossentropy",
                metrics=["accuracy", "precision", "recall", "AUC"],
            )

            logger.info(
                f"Neural network architecture built: {len(hidden_layers)} hidden layers"
            )
            return model

        except Exception as e:
            logger.error(f"Error building neural network model: {e}")
            raise

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "CoralNeuralNetwork":
        """
        Train the Neural Network model.

        Args:
            X_train: Training features
            y_train: Training targets

        Returns:
            Self for method chaining
        """
        logger.info("Training Neural Network model...")

        try:
            # Store feature names
            self.feature_names = X_train.columns.tolist()

            # Convert all data to numeric (Neural Networks need numeric input only)
            X_train_numeric = X_train.copy()

            # Handle categorical columns
            for col in X_train_numeric.columns:
                if (
                    X_train_numeric[col].dtype == "category"
                    or X_train_numeric[col].dtype == "object"
                ):
                    # Convert categorical to numeric codes
                    X_train_numeric[col] = pd.Categorical(X_train_numeric[col]).codes

            # Handle any remaining NaN values in numeric data
            numeric_cols = X_train_numeric.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if X_train_numeric[col].isnull().any():
                    median_val = X_train_numeric[col].median()
                    if pd.isna(median_val):  # If all values are NaN
                        median_val = 0
                    X_train_numeric[col] = X_train_numeric[col].fillna(median_val)

            # Ensure all data is numeric
            X_train_clean = X_train_numeric.astype(float)

            # Scale features for neural network
            X_train_scaled = self.scaler.fit_transform(X_train_clean)

            # Build model
            self.input_dim = X_train_scaled.shape[1]
            self.model = self._build_model(self.input_dim)

            # Set up callbacks
            callbacks = []

            # Early stopping
            early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=self.nn_config.get("early_stopping_patience", 10),
                restore_best_weights=True,
                verbose=0,
            )
            callbacks.append(early_stopping)

            # Learning rate reduction
            lr_reduction = ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=0
            )
            callbacks.append(lr_reduction)

            # Calculate class weights for imbalanced data
            class_weights = self.nn_config.get("class_weight", {0: 0.55, 1: 2.45})

            # Train the model with class weights
            history = self.model.fit(
                X_train_scaled,
                y_train,
                epochs=self.nn_config.get("epochs", 150),
                batch_size=self.nn_config.get("batch_size", 64),
                validation_split=self.nn_config.get("validation_split", 0.25),
                class_weight=class_weights,
                callbacks=callbacks,
                verbose=0,  # Reduce output verbosity
            )

            self.is_fitted = True
            self.training_history = history

            # Calculate feature importance using permutation importance
            self._calculate_feature_importance(X_train_clean, y_train)

            logger.info("Neural Network model training completed successfully")
            return self

        except Exception as e:
            logger.error(f"Error training Neural Network model: {e}")
            raise

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained Neural Network model.

        Args:
            X_test: Test features

        Returns:
            Predicted class labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Get probabilities and apply optimal threshold
            probabilities = self.predict_proba(X_test)
            if probabilities.ndim == 2:
                probabilities = probabilities[:, 1]

            predictions = (probabilities >= self.optimal_threshold).astype(int)
            return predictions

        except Exception as e:
            logger.error(f"Error making predictions with Neural Network model: {e}")
            raise

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using the trained Neural Network model.

        Args:
            X_test: Test features

        Returns:
            Predicted probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Convert all data to numeric (same as training)
            X_test_numeric = X_test.copy()

            # Handle categorical columns
            for col in X_test_numeric.columns:
                if (
                    X_test_numeric[col].dtype == "category"
                    or X_test_numeric[col].dtype == "object"
                ):
                    # Convert categorical to numeric codes
                    X_test_numeric[col] = pd.Categorical(X_test_numeric[col]).codes

            # Handle any remaining NaN values in numeric data
            numeric_cols = X_test_numeric.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if X_test_numeric[col].isnull().any():
                    median_val = X_test_numeric[col].median()
                    if pd.isna(median_val):  # If all values are NaN
                        median_val = 0
                    X_test_numeric[col] = X_test_numeric[col].fillna(median_val)

            # Ensure all data is numeric
            X_test_clean = X_test_numeric.astype(float)

            # Scale features
            X_test_scaled = self.scaler.transform(X_test_clean)

            # Predict probabilities
            probabilities = self.model.predict(X_test_scaled, verbose=0)

            # Convert to binary classification format (negative class, positive class)
            prob_negative = 1 - probabilities.flatten()
            prob_positive = probabilities.flatten()

            return np.column_stack([prob_negative, prob_positive])

        except Exception as e:
            logger.error(
                f"Error predicting probabilities with Neural Network model: {e}"
            )
            raise

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores from the trained Neural Network model.

        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return self.feature_importance_

    def _calculate_feature_importance(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> None:
        """
        Calculate feature importance using permutation importance.

        Args:
            X_train: Training features
            y_train: Training targets
        """
        try:
            logger.info(
                "Calculating feature importance for Neural Network using permutation method"
            )

            # Scale training data
            X_train_scaled = self.scaler.transform(X_train)

            # Get baseline accuracy
            baseline_predictions = self.model.predict(X_train_scaled, verbose=0)
            baseline_accuracy = accuracy_score(
                y_train, (baseline_predictions > 0.5).astype(int)
            )

            # Calculate permutation importance
            importance_scores = []

            for i, feature_name in enumerate(self.feature_names):
                # Create permuted version of the data
                X_permuted = X_train_scaled.copy()
                np.random.shuffle(X_permuted[:, i])  # Shuffle the i-th feature

                # Get predictions with permuted feature
                permuted_predictions = self.model.predict(X_permuted, verbose=0)
                permuted_accuracy = accuracy_score(
                    y_train, (permuted_predictions > 0.5).astype(int)
                )

                # Importance is the decrease in accuracy
                importance = baseline_accuracy - permuted_accuracy
                importance_scores.append(max(0, importance))  # Ensure non-negative

            # Normalize importance scores
            total_importance = sum(importance_scores)
            if total_importance > 0:
                importance_scores = [
                    score / total_importance for score in importance_scores
                ]

            # Create feature importance dictionary
            self.feature_importance_ = dict(zip(self.feature_names, importance_scores))

            logger.info("Feature importance calculated for Neural Network model")

        except Exception as e:
            logger.error(
                f"Error calculating feature importance for Neural Network: {e}"
            )
            # Fallback: use uniform importance
            uniform_importance = 1.0 / len(self.feature_names)
            self.feature_importance_ = {
                name: uniform_importance for name in self.feature_names
            }

    def _custom_cross_validate(
        self, X: pd.DataFrame, y: pd.Series, cv_folds: int, random_state: int
    ) -> Dict[str, float]:
        """
        Enhanced custom cross-validation implementation for Neural Networks.

        Args:
            X: Features
            y: Targets
            cv_folds: Number of cross-validation folds
            random_state: Random state for reproducibility

        Returns:
            Dictionary of enhanced cross-validation metrics
        """
        try:
            from sklearn.model_selection import StratifiedKFold
            from sklearn.metrics import precision_score, recall_score

            logger.info(f"Starting enhanced Neural Network cross-validation with {cv_folds} folds")

            # Create cross-validation strategy
            cv = StratifiedKFold(
                n_splits=cv_folds, shuffle=True, random_state=random_state
            )

            # Store original model and scaler
            original_model = self.model
            original_scaler = self.scaler

            # Enhanced lists to store fold results
            fold_metrics = {
                'accuracy': [],
                'f1_weighted': [],
                'precision_weighted': [],
                'recall_weighted': [],
                'roc_auc': []
            }

            # Perform cross-validation
            for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                logger.info(f"Processing Neural Network fold {fold + 1}/{cv_folds}")

                try:
                    # Split data
                    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]

                    # Create new model and scaler for this fold
                    self.scaler = StandardScaler()

                    # Process training data
                    X_fold_train_numeric = self._convert_to_numeric(X_fold_train)
                    X_fold_train_scaled = self.scaler.fit_transform(X_fold_train_numeric)

                    # Process validation data
                    X_fold_val_numeric = self._convert_to_numeric(X_fold_val)
                    X_fold_val_scaled = self.scaler.transform(X_fold_val_numeric)

                    # Build and train model for this fold
                    self.model = self._build_model(X_fold_train_scaled.shape[1])

                    # Enhanced training with early stopping for CV
                    from tensorflow.keras.callbacks import EarlyStopping
                    
                    early_stopping = EarlyStopping(
                        monitor='val_loss',
                        patience=5,
                        restore_best_weights=True,
                        verbose=0
                    )

                    # Train with optimized parameters for CV
                    history = self.model.fit(
                        X_fold_train_scaled,
                        y_fold_train,
                        epochs=min(30, self.nn_config.get("epochs", 100)),  # Reduced for CV
                        batch_size=self.nn_config.get("batch_size", 32),
                        validation_split=0.15,  # Internal validation
                        callbacks=[early_stopping],
                        verbose=0,
                    )

                    # Make predictions
                    y_pred_proba = self.model.predict(X_fold_val_scaled, verbose=0)
                    y_pred = (y_pred_proba > 0.5).astype(int).flatten()

                    # Calculate comprehensive metrics
                    fold_metrics['accuracy'].append(accuracy_score(y_fold_val, y_pred))
                    fold_metrics['f1_weighted'].append(f1_score(y_fold_val, y_pred, average="weighted", zero_division=0))
                    fold_metrics['precision_weighted'].append(precision_score(y_fold_val, y_pred, average="weighted", zero_division=0))
                    fold_metrics['recall_weighted'].append(recall_score(y_fold_val, y_pred, average="weighted", zero_division=0))
                    fold_metrics['roc_auc'].append(roc_auc_score(y_fold_val, y_pred_proba.flatten()))

                    logger.debug(f"Fold {fold + 1} completed - Accuracy: {fold_metrics['accuracy'][-1]:.4f}")

                except Exception as fold_error:
                    logger.warning(f"Error in Neural Network fold {fold + 1}: {fold_error}")
                    # Add default values for failed fold
                    for metric in fold_metrics:
                        fold_metrics[metric].append(0.0 if metric != 'roc_auc' else 0.5)

            # Restore original model and scaler
            self.model = original_model
            self.scaler = original_scaler

            # Calculate enhanced statistics
            cv_scores = {}
            for metric_name, scores in fold_metrics.items():
                if scores:  # Only process if we have scores
                    scores_array = np.array(scores)
                    cv_scores[f"cv_{metric_name}_mean"] = scores_array.mean()
                    cv_scores[f"cv_{metric_name}_std"] = scores_array.std()
                    cv_scores[f"cv_{metric_name}_min"] = scores_array.min()
                    cv_scores[f"cv_{metric_name}_max"] = scores_array.max()
                    cv_scores[f"cv_{metric_name}_scores"] = scores

            # Add confidence intervals
            cv_scores = self._add_confidence_intervals(cv_scores)

            # Log enhanced results
            logger.info(f"Enhanced Neural Network cross-validation complete:")
            logger.info(f"  Accuracy: {cv_scores.get('cv_accuracy_mean', 0):.4f} ± {cv_scores.get('cv_accuracy_std', 0):.4f}")
            logger.info(f"  F1-Score: {cv_scores.get('cv_f1_weighted_mean', 0):.4f} ± {cv_scores.get('cv_f1_weighted_std', 0):.4f}")
            logger.info(f"  ROC-AUC: {cv_scores.get('cv_roc_auc_mean', 0):.4f} ± {cv_scores.get('cv_roc_auc_std', 0):.4f}")

            return cv_scores

        except Exception as e:
            logger.error(f"Error in enhanced Neural Network cross-validation: {e}")
            # Return enhanced default values
            return {
                "cv_accuracy_mean": 0.0, "cv_accuracy_std": 0.0,
                "cv_f1_weighted_mean": 0.0, "cv_f1_weighted_std": 0.0,
                "cv_precision_weighted_mean": 0.0, "cv_precision_weighted_std": 0.0,
                "cv_recall_weighted_mean": 0.0, "cv_recall_weighted_std": 0.0,
                "cv_roc_auc_mean": 0.5, "cv_roc_auc_std": 0.0,
            }

    def _convert_to_numeric(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Convert DataFrame to numeric format for Neural Network processing.

        Args:
            X: Input DataFrame

        Returns:
            Numeric DataFrame
        """
        X_numeric = X.copy()

        # Handle categorical columns
        for col in X_numeric.columns:
            if X_numeric[col].dtype == "category" or X_numeric[col].dtype == "object":
                # Convert categorical to numeric codes
                X_numeric[col] = pd.Categorical(X_numeric[col]).codes

        # Handle any remaining NaN values in numeric data
        numeric_cols = X_numeric.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X_numeric[col].isnull().any():
                median_val = X_numeric[col].median()
                if pd.isna(median_val):  # If all values are NaN
                    median_val = 0
                X_numeric[col] = X_numeric[col].fillna(median_val)

        # Ensure all data is numeric
        return X_numeric.astype(float)


def create_model(model_type: str, config: Dict) -> BaseCoralModel:
    """
    Factory function to create model instances.

    Args:
        model_type: Type of model ('xgboost', 'neural_network', or 'ensemble')
        config: Configuration dictionary

    Returns:
        Model instance
    """
    if model_type.lower() == "xgboost":
        return CoralXGBoostModel(config)
    elif model_type.lower() == "neural_network":
        return CoralNeuralNetwork(config)
    elif model_type.lower() == "ensemble":
        return EnsembleCoralModel(config)
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. Supported types: 'xgboost', 'neural_network', 'ensemble'"
        )


def compare_models(
    models: Dict[str, BaseCoralModel], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """
    Compare performance of multiple models.

    Args:
        models: Dictionary of model name to model instance
        X_test: Test features
        y_test: Test targets

    Returns:
        DataFrame with comparison results
    """
    logger.info("Comparing model performances")

    try:
        comparison_results = []

        for model_name, model in models.items():
            if not model.is_fitted:
                logger.warning(f"Model {model_name} is not fitted, skipping comparison")
                continue

            # Evaluate model
            metrics = model.evaluate(X_test, y_test)
            metrics["model"] = model_name
            comparison_results.append(metrics)

        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results)

        if not comparison_df.empty:
            # Sort by accuracy (or another metric)
            comparison_df = comparison_df.sort_values("accuracy", ascending=False)
            logger.info("Model comparison completed")

        return comparison_df

    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        raise


class EnsembleCoralModel(BaseCoralModel):
    """
    Ensemble model combining XGBoost and Neural Network predictions.
    """

    def __init__(self, config: Dict):
        """Initialize ensemble model."""
        super().__init__(config, "Ensemble")
        self.xgb_model = None
        self.nn_model = None
        self.ensemble_weights = config.get("ensemble", {}).get("weights", [0.6, 0.4])

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "EnsembleCoralModel":
        """Train both base models."""
        logger.info("Training ensemble model components...")

        try:
            # Train XGBoost
            self.xgb_model = CoralXGBoostModel(self.config)
            self.xgb_model.fit(X_train, y_train)

            # Train Neural Network if available
            if TENSORFLOW_AVAILABLE:
                self.nn_model = CoralNeuralNetwork(self.config)
                self.nn_model.fit(X_train, y_train)

            self.is_fitted = True
            self.feature_names = X_train.columns.tolist()

            # Calculate combined feature importance
            self._calculate_ensemble_feature_importance()

            logger.info("Ensemble model training completed")
            return self

        except Exception as e:
            logger.error(f"Error training ensemble model: {e}")
            raise

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Make ensemble predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Get probabilities and apply optimal threshold
            probabilities = self.predict_proba(X_test)
            if probabilities.ndim == 2:
                probabilities = probabilities[:, 1]

            predictions = (probabilities >= self.optimal_threshold).astype(int)
            return predictions

        except Exception as e:
            logger.error(f"Error making ensemble predictions: {e}")
            raise

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Predict ensemble probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            # Get XGBoost predictions
            xgb_pred_proba = self.xgb_model.predict_proba(X_test)[:, 1]

            if self.nn_model is not None:
                # Get Neural Network predictions
                nn_pred_proba = self.nn_model.predict_proba(X_test)[:, 1]

                # Weighted ensemble
                ensemble_proba = (
                    self.ensemble_weights[0] * xgb_pred_proba
                    + self.ensemble_weights[1] * nn_pred_proba
                )
            else:
                # Use only XGBoost if NN not available
                ensemble_proba = xgb_pred_proba

            # Convert to binary classification format
            prob_negative = 1 - ensemble_proba
            prob_positive = ensemble_proba

            return np.column_stack([prob_negative, prob_positive])

        except Exception as e:
            logger.error(f"Error predicting ensemble probabilities: {e}")
            raise

    def get_feature_importance(self) -> Dict[str, float]:
        """Get ensemble feature importance."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return self.feature_importance_

    def cross_validate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Perform cross-validation on the ensemble model.

        Args:
            X: Features
            y: Targets

        Returns:
            Dictionary of cross-validation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before cross-validation")

        logger.info("Performing cross-validation for Ensemble")

        try:
            # Use XGBoost cross-validation as proxy since ensemble uses both models
            if self.xgb_model is not None:
                return self.xgb_model.cross_validate(X, y)
            else:
                # Fallback to basic metrics
                return {
                    "cv_accuracy_mean": 0.0,
                    "cv_accuracy_std": 0.0,
                    "cv_f1_mean": 0.0,
                    "cv_f1_std": 0.0,
                    "cv_roc_auc_mean": 0.0,
                    "cv_roc_auc_std": 0.0,
                }

        except Exception as e:
            logger.error(f"Error in cross-validation for Ensemble: {e}")
            return {
                "cv_accuracy_mean": 0.0,
                "cv_accuracy_std": 0.0,
                "cv_f1_mean": 0.0,
                "cv_f1_std": 0.0,
                "cv_roc_auc_mean": 0.0,
                "cv_roc_auc_std": 0.0,
            }

    def _calculate_ensemble_feature_importance(self) -> None:
        """Calculate weighted ensemble feature importance."""
        try:
            xgb_importance = self.xgb_model.get_feature_importance()

            if self.nn_model is not None:
                nn_importance = self.nn_model.get_feature_importance()

                # Weighted combination
                ensemble_importance = {}
                for feature in self.feature_names:
                    xgb_imp = xgb_importance.get(feature, 0)
                    nn_imp = nn_importance.get(feature, 0)
                    ensemble_importance[feature] = (
                        self.ensemble_weights[0] * xgb_imp
                        + self.ensemble_weights[1] * nn_imp
                    )
            else:
                ensemble_importance = xgb_importance

            self.feature_importance_ = ensemble_importance

        except Exception as e:
            logger.error(f"Error calculating ensemble feature importance: {e}")
            self.feature_importance_ = {}
