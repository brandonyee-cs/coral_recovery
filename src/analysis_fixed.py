"""
Coral Recovery Prediction - FIXED Data Processing and Analysis Module
This version removes all data leakage issues identified in the analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import yaml

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CoralDataProcessorFixed:
    """
    FIXED version of CoralDataProcessor that eliminates data leakage.
    
    Key changes:
    - Removes all future health measurements (t1, t2)
    - Implements temporal data splitting
    - Removes duplicate samples
    - Only uses information available at prediction time
    """
    
    def __init__(self, config_path: str = "config_fixed.yaml"):
        """Initialize the fixed data processor."""
        self.config = self._load_config(config_path)
        self.data_path = self.config['data']['data_path']
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.target_column = self.config['data']['target_column']
        
        # Blacklisted features that cause leakage
        self.leakage_features = [
            'coral_health_t1_mean',
            'coral_health_t2_mean',
            'health_change_t1',
            'health_change_t2', 
            'total_health_change',
            'health_t1',
            'health_t2'
        ]
        
        os.makedirs(self.config['analysis']['output_dir'], exist_ok=True)
        logger.info("Fixed CoralDataProcessor initialized - leakage protection enabled")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise
    
    def load_coral_data(self) -> pd.DataFrame:
        """Load and immediately clean the coral dataset to prevent leakage."""
        logger.info("Loading coral bleaching dataset with leakage protection...")
        
        try:
            primary_file = self.config['data']['primary_file']
            file_path = os.path.join(self.data_path, primary_file)
            
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Primary data file not found: {file_path}")
            
            df = pd.read_csv(file_path, low_memory=False)
            logger.info(f"Loaded dataset: {df.shape}")
            
            # IMMEDIATELY remove leakage features
            leakage_cols_present = [col for col in self.leakage_features if col in df.columns]
            if leakage_cols_present:
                logger.warning(f"🚨 REMOVING LEAKAGE FEATURES: {leakage_cols_present}")
                df = df.drop(columns=leakage_cols_present)
            
            # Remove duplicates immediately
            initial_rows = len(df)
            df = df.drop_duplicates()
            removed_duplicates = initial_rows - len(df)
            if removed_duplicates > 0:
                logger.info(f"Removed {removed_duplicates} duplicate samples")
            
            # Validate target column
            if self.target_column in df.columns:
                target_dist = df[self.target_column].value_counts()
                logger.info(f"Target distribution: {dict(target_dist)}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading coral data: {e}")
            raise
    
    def clean_and_prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean data with additional leakage protection."""
        logger.info("Cleaning data with leakage protection...")
        
        try:
            df_clean = df.copy()
            
            # Double-check for any leakage features that might have been missed
            remaining_leakage = [col for col in df_clean.columns 
                               if any(leak in col.lower() for leak in ['_t1_', '_t2_', 'health_change'])]
            
            if remaining_leakage:
                logger.warning(f"🚨 FOUND ADDITIONAL LEAKAGE FEATURES: {remaining_leakage}")
                df_clean = df_clean.drop(columns=remaining_leakage)
            
            # Remove rows with missing target values
            if self.target_column in df_clean.columns:
                initial_rows = len(df_clean)
                df_clean = df_clean.dropna(subset=[self.target_column])
                removed_rows = initial_rows - len(df_clean)
                if removed_rows > 0:
                    logger.info(f"Removed {removed_rows} rows with missing target values")
            
            # Clean column names
            df_clean.columns = [col.replace('/', '_').replace('(', '_').replace(')', '_')
                              .replace(' ', '_').replace('-', '_') for col in df_clean.columns]
            
            # Remove completely empty columns
            empty_cols = df_clean.columns[df_clean.isnull().all()].tolist()
            if empty_cols:
                df_clean = df_clean.drop(columns=empty_cols)
                logger.info(f"Removed {len(empty_cols)} empty columns")
            
            # Remove columns with >80% missing values (except target)
            missing_threshold = 0.8
            high_missing_cols = []
            for col in df_clean.columns:
                if col != self.target_column:
                    missing_pct = df_clean[col].isnull().sum() / len(df_clean)
                    if missing_pct > missing_threshold:
                        high_missing_cols.append(col)
            
            if high_missing_cols:
                df_clean = df_clean.drop(columns=high_missing_cols)
                logger.info(f"Removed {len(high_missing_cols)} columns with >80% missing")
            
            # Remove single-value columns
            single_value_cols = []
            for col in df_clean.columns:
                if col != self.target_column and df_clean[col].nunique() <= 1:
                    single_value_cols.append(col)
            
            if single_value_cols:
                df_clean = df_clean.drop(columns=single_value_cols)
                logger.info(f"Removed {len(single_value_cols)} single-value columns")
            
            logger.info(f"✅ Data cleaning complete. Final shape: {df_clean.shape}")
            return df_clean
            
        except Exception as e:
            logger.error(f"Error cleaning data: {e}")
            raise
    
    def validate_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate target variable and ensure it's not derived from future data."""
        logger.info("Validating target variable for leakage...")
        
        try:
            df = df.copy()
            
            if self.target_column not in df.columns:
                raise ValueError(f"Target column '{self.target_column}' not found")
            
            # Convert to numeric
            df[self.target_column] = pd.to_numeric(df[self.target_column], errors='coerce')
            
            # Remove missing targets
            initial_rows = len(df)
            df = df.dropna(subset=[self.target_column])
            removed_rows = initial_rows - len(df)
            if removed_rows > 0:
                logger.info(f"Removed {removed_rows} rows with missing targets")
            
            # Check target values
            unique_values = sorted(df[self.target_column].unique())
            logger.info(f"Target unique values: {unique_values}")
            
            # Convert to binary if needed
            if len(unique_values) == 2:
                min_val, max_val = min(unique_values), max(unique_values)
                df[self.target_column] = df[self.target_column].map({min_val: 0, max_val: 1})
                logger.info("Converted target to binary (0/1)")
            elif len(unique_values) > 2:
                # For multi-class, convert to binary using threshold
                threshold = df[self.target_column].median()
                df[self.target_column] = (df[self.target_column] > threshold).astype(int)
                logger.info(f"Converted multi-class to binary using threshold {threshold}")
            
            recovery_rate = df[self.target_column].mean()
            logger.info(f"✅ Target validated. Recovery rate: {recovery_rate:.2%}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error validating target: {e}")
            raise
    
    def perform_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        FIXED feature engineering that only uses information available at prediction time.
        
        REMOVED:
        - All temporal health change features
        - Any features using t1 or t2 measurements
        
        KEPT:
        - Environmental features (depth, DHW, sedimentation, waves)
        - Initial coral characteristics
        - Spatial features
        """
        logger.info("Starting FIXED feature engineering (no leakage)...")
        
        try:
            df_engineered = df.copy()
            
            # 1. Depth-based features (available at prediction time)
            if 'depth_m' in df_engineered.columns:
                depth_bins = pd.cut(df_engineered['depth_m'], 
                                  bins=[0, 1.5, 3, 4, float('inf')], 
                                  labels=[0, 1, 2, 3])
                df_engineered['depth_category'] = depth_bins.astype(float)
                df_engineered['is_deep_site'] = (df_engineered['depth_m'] > 3).astype(int)
                logger.info("✅ Created depth-based features")
            
            # 2. Thermal stress features (available at prediction time)
            dhw_cols = ['dhw', 'mean_dhw', 'max_dhw']
            available_dhw_cols = [col for col in dhw_cols if col in df_engineered.columns]
            
            if available_dhw_cols:
                if 'max_dhw' in df_engineered.columns and 'dhw' in df_engineered.columns:
                    df_engineered['dhw_range'] = df_engineered['max_dhw'] - df_engineered['dhw']
                
                if 'dhw' in df_engineered.columns:
                    thermal_bins = pd.cut(df_engineered['dhw'], 
                                        bins=[0, 2, 4, 8, float('inf')], 
                                        labels=[0, 1, 2, 3])
                    df_engineered['thermal_stress_level'] = thermal_bins.astype(float)
                logger.info("✅ Created thermal stress features")
            
            # 3. Sedimentation features (environmental, available at prediction time)
            sedimentation_cols = [col for col in df_engineered.columns 
                                if 'g_day' in col and '_mean' in col]
            if sedimentation_cols:
                df_engineered['avg_sedimentation'] = df_engineered[sedimentation_cols].mean(axis=1)
                df_engineered['max_sedimentation'] = df_engineered[sedimentation_cols].max(axis=1)
                df_engineered['sedimentation_variability'] = df_engineered[sedimentation_cols].std(axis=1)
                
                sed_threshold = df_engineered['avg_sedimentation'].quantile(0.75)
                df_engineered['high_sedimentation'] = (df_engineered['avg_sedimentation'] > sed_threshold).astype(int)
                logger.info("✅ Created sedimentation features")
            
            # 4. Wave energy features (environmental, available at prediction time)
            wave_cols = ['rms_mean', 'rms_std', 'height_mean', 'height_std']
            available_wave_cols = [col for col in wave_cols if col in df_engineered.columns]
            
            if available_wave_cols:
                if 'rms_mean' in df_engineered.columns and 'height_mean' in df_engineered.columns:
                    rms_clean = df_engineered['rms_mean'].fillna(0)
                    height_clean = df_engineered['height_mean'].fillna(0)
                    df_engineered['wave_energy_index'] = rms_clean * height_clean
                
                if 'rms_std' in df_engineered.columns and 'height_std' in df_engineered.columns:
                    rms_std_clean = df_engineered['rms_std'].fillna(0)
                    height_std_clean = df_engineered['height_std'].fillna(0)
                    df_engineered['wave_variability'] = rms_std_clean + height_std_clean
                logger.info("✅ Created wave energy features")
            
            # 5. ONLY initial coral characteristics (no future health data)
            if 'coral_health_initial_mean' in df_engineered.columns:
                # Create categories based on initial health only
                initial_health = df_engineered['coral_health_initial_mean'].fillna(
                    df_engineered['coral_health_initial_mean'].median())
                
                health_bins = pd.cut(initial_health, bins=3, labels=[0, 1, 2])
                df_engineered['initial_health_category'] = health_bins.astype(float)
                
                # Binary healthy/unhealthy based on initial state only
                health_threshold = initial_health.median()
                df_engineered['initially_healthy'] = (initial_health > health_threshold).astype(int)
                logger.info("✅ Created initial health features (no leakage)")
            
            # 6. Coral size features (available at prediction time)
            if 'coral_length_cm_mean' in df_engineered.columns and 'coral_width_cm_mean' in df_engineered.columns:
                length_clean = df_engineered['coral_length_cm_mean'].fillna(
                    df_engineered['coral_length_cm_mean'].median())
                width_clean = df_engineered['coral_width_cm_mean'].fillna(
                    df_engineered['coral_width_cm_mean'].median())
                
                df_engineered['coral_area_estimate'] = length_clean * width_clean
                df_engineered['coral_aspect_ratio'] = length_clean / (width_clean + 0.001)
                df_engineered['coral_perimeter_estimate'] = 2 * (length_clean + width_clean)
                logger.info("✅ Created coral size features")
            
            # 7. Spatial features (available at prediction time)
            if 'lat' in df_engineered.columns and 'lon' in df_engineered.columns:
                center_lat = df_engineered['lat'].mean()
                center_lon = df_engineered['lon'].mean()
                df_engineered['distance_from_center'] = np.sqrt(
                    (df_engineered['lat'] - center_lat)**2 + 
                    (df_engineered['lon'] - center_lon)**2
                )
                logger.info("✅ Created spatial features")
            
            # 8. Environmental stress interactions (no future data)
            if 'depth_m' in df_engineered.columns and 'dhw' in df_engineered.columns:
                depth_clean = df_engineered['depth_m'].fillna(df_engineered['depth_m'].median())
                dhw_clean = df_engineered['dhw'].fillna(df_engineered['dhw'].median())
                
                df_engineered['depth_thermal_protection'] = depth_clean / (dhw_clean + 0.1)
                df_engineered['thermal_stress_per_depth'] = dhw_clean / (depth_clean + 0.1)
                logger.info("✅ Created environmental interaction features")
            
            # 9. Polynomial features for key environmental variables
            if 'dhw' in df_engineered.columns:
                dhw_clean = df_engineered['dhw'].fillna(df_engineered['dhw'].median())
                df_engineered['dhw_squared'] = dhw_clean ** 2
                df_engineered['dhw_log'] = np.log1p(dhw_clean)
            
            if 'depth_m' in df_engineered.columns:
                depth_clean = df_engineered['depth_m'].fillna(df_engineered['depth_m'].median())
                df_engineered['depth_squared'] = depth_clean ** 2
                df_engineered['depth_log'] = np.log1p(depth_clean)
            
            # REMOVED: All temporal health change features (LEAKAGE)
            # REMOVED: Any features using t1 or t2 measurements
            
            logger.info(f"✅ FIXED feature engineering complete. Shape: {df_engineered.shape}")
            logger.info("🛡️  No future data used - leakage eliminated")
            
            return df_engineered
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {e}")
            raise
    
    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess features with leakage protection."""
        logger.info("Preprocessing features with leakage protection...")
        
        try:
            df_processed = df.copy()
            
            # Final leakage check
            leakage_check = [col for col in df_processed.columns 
                           if any(leak in col.lower() for leak in ['_t1', '_t2', 'health_change'])]
            
            if leakage_check:
                logger.error(f"🚨 LEAKAGE DETECTED IN PREPROCESSING: {leakage_check}")
                raise ValueError(f"Leakage features found: {leakage_check}")
            
            # Handle missing values
            missing_strategy = self.config['analysis']['preprocessing']['handle_missing']
            
            numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
            
            # Remove target from preprocessing
            if self.target_column in numeric_cols:
                numeric_cols.remove(self.target_column)
            if self.target_column in categorical_cols:
                categorical_cols.remove(self.target_column)
            
            # Handle numeric missing values
            if numeric_cols:
                for col in numeric_cols:
                    if df_processed[col].isnull().any():
                        if missing_strategy == 'median':
                            fill_value = df_processed[col].median()
                        elif missing_strategy == 'mean':
                            fill_value = df_processed[col].mean()
                        else:
                            continue
                        
                        if pd.isna(fill_value):
                            fill_value = 0
                        
                        df_processed[col] = df_processed[col].fillna(fill_value)
            
            # Handle categorical missing values
            if categorical_cols:
                for col in categorical_cols:
                    df_processed[col] = df_processed[col].fillna('Unknown')
            
            # Encode categorical variables
            encoding_method = self.config['analysis']['preprocessing']['encode_categorical']
            
            if categorical_cols and encoding_method == 'label':
                for col in categorical_cols:
                    le = LabelEncoder()
                    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                    self.label_encoders[col] = le
            
            # Scale features if requested
            if self.config['analysis']['preprocessing']['scale_features']:
                numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
                if self.target_column in numeric_features:
                    numeric_features.remove(self.target_column)
                
                if numeric_features:
                    df_processed[numeric_features] = self.scaler.fit_transform(df_processed[numeric_features])
            
            self.feature_names = [col for col in df_processed.columns if col != self.target_column]
            
            logger.info(f"✅ Preprocessing complete. Features: {len(self.feature_names)}")
            return df_processed
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            raise
    
    def split_data_temporal(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        FIXED data splitting using temporal approach to prevent leakage.
        """
        logger.info("Performing TEMPORAL data split to prevent leakage...")
        
        try:
            X = df.drop(columns=[self.target_column])
            y = df[self.target_column]
            
            # Check if we have date information for temporal splitting
            if 'date' in df.columns:
                logger.info("Using temporal splitting based on date column")
                
                # Convert date to datetime
                df_with_date = df.copy()
                df_with_date['date_parsed'] = pd.to_datetime(df_with_date['date'], errors='coerce')
                
                # Sort by date
                df_sorted = df_with_date.sort_values('date_parsed')
                
                # Use 80% earliest data for training, 20% latest for testing
                split_idx = int(len(df_sorted) * 0.8)
                
                train_indices = df_sorted.index[:split_idx]
                test_indices = df_sorted.index[split_idx:]
                
                X_train = X.loc[train_indices]
                X_test = X.loc[test_indices]
                y_train = y.loc[train_indices]
                y_test = y.loc[test_indices]
                
                logger.info(f"Temporal split: Train on earliest 80% of data, test on latest 20%")
                
            else:
                logger.warning("No date column found - using stratified random split")
                # Fall back to stratified random split
                test_size = self.config['data']['test_size']
                random_state = self.config['data']['random_state']
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state,
                    stratify=y if len(y.unique()) > 1 else None
                )
            
            logger.info(f"✅ Data split complete. Train: {X_train.shape}, Test: {X_test.shape}")
            logger.info(f"Train recovery rate: {y_train.mean():.2%}")
            logger.info(f"Test recovery rate: {y_test.mean():.2%}")
            
            return X_train, X_test, y_train, y_test
            
        except Exception as e:
            logger.error(f"Error splitting data: {e}")
            raise
    
    def perform_feature_selection(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, List[str]]:
        """Feature selection with leakage protection."""
        logger.info("Performing feature selection with leakage protection...")
        
        try:
            # Final leakage check before feature selection
            leakage_features_found = [col for col in X.columns 
                                    if any(leak in col.lower() for leak in ['_t1', '_t2', 'health_change'])]
            
            if leakage_features_found:
                logger.error(f"🚨 LEAKAGE FEATURES IN FEATURE SELECTION: {leakage_features_found}")
                raise ValueError(f"Leakage features detected: {leakage_features_found}")
            
            method = self.config['analysis']['feature_selection']['method']
            k_best = self.config['analysis']['feature_selection']['k_best']
            
            if method == 'mutual_info':
                numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
                
                if len(numeric_features) == 0:
                    logger.warning("No numeric features for selection")
                    return X, X.columns.tolist()
                
                X_numeric = X[numeric_features].fillna(X[numeric_features].median())
                
                selector = SelectKBest(score_func=mutual_info_classif, k=min(k_best, X_numeric.shape[1]))
                X_selected_numeric = selector.fit_transform(X_numeric, y)
                
                selected_numeric_features = X_numeric.columns[selector.get_support()].tolist()
                categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
                
                all_selected_features = selected_numeric_features + categorical_features
                X_selected_df = X[all_selected_features].copy()
                
                logger.info(f"✅ Selected {len(selected_numeric_features)} numeric + {len(categorical_features)} categorical features")
                return X_selected_df, all_selected_features
            
            else:
                logger.info("Using all features (no selection)")
                return X, X.columns.tolist()
            
        except Exception as e:
            logger.error(f"Error in feature selection: {e}")
            raise