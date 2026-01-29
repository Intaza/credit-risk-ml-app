APP_CSV = "data/application_record.csv"
CREDIT_CSV = "data/credit_record.csv"
MODEL_PATH = "model/synthetic_credit_model.pkl"

# Cell 2: model class + helpers
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.utils import resample
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# imblearn for SMOTENC
from imblearn.over_sampling import SMOTENC

class CreditCardModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_cols = None        # columns used by model
        self.modes = {}                 # most-frequent original string per categorical col

    def load_and_preprocess_data(self, app_path, credit_path, sample_size=20000):
        """Load CSVs and produce merged dataframe with TARGET (1 approve, 0 not)"""
        app_df = pd.read_csv(app_path)
        credit_df = pd.read_csv(credit_path)

        # sample application records to limit memory if necessary
        if len(app_df) > sample_size:
            app_df = app_df.sample(n=sample_size, random_state=42)

        # Create target: if any STATUS in 2..5 => NOT approved (0) else approved (1)
        def get_approval_status(status_series):
            numeric_status = pd.to_numeric(status_series, errors='coerce')
            return 0 if ((numeric_status >= 2) & (numeric_status <= 5)).any() else 1

        credit_status = credit_df.groupby('ID')['STATUS'].apply(get_approval_status).reset_index()
        credit_status.columns = ['ID', 'TARGET']

        merged_df = pd.merge(app_df, credit_status, on='ID', how='inner')
        print(f"Merged dataset size: {len(merged_df)}")
        return merged_df

    def preprocess_features(self, df):
        """Prepare X, y and store feature list and label encoders (no scaling)"""
        df = df.copy()
        # drop ID if present
        if 'ID' in df.columns:
            df = df.drop('ID', axis=1)

        # categorical columns to encode (only if present)
        categorical_cols = [
            'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'NAME_INCOME_TYPE',
            'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE'
        ]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown').astype(str)
                # store mode (original string) to handle unseen labels later
                try:
                    self.modes[col] = df[col].mode()[0]
                except Exception:
                    self.modes[col] = 'Unknown'
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        # DAYS_BIRTH: convert to positive ages-in-days if present
        if 'DAYS_BIRTH' in df.columns:
            df['DAYS_BIRTH'] = df['DAYS_BIRTH'].abs()

        # DAYS_EMPLOYED: convert positive (likely error) to NaN then fill median
        if 'DAYS_EMPLOYED' in df.columns:
            df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].apply(lambda x: np.nan if x > 0 else abs(x))
            df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].fillna(df['DAYS_EMPLOYED'].median())

        # fill numeric NaNs with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # choose features (only keep ones that exist)
        feature_cols = [
            'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
            'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
            'NAME_HOUSING_TYPE', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'FLAG_WORK_PHONE', 'FLAG_PHONE',
            'FLAG_EMAIL', 'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS'
        ]
        feature_cols = [c for c in feature_cols if c in df.columns]

        X = df[feature_cols]
        y = df['TARGET']
        self.feature_cols = feature_cols
        return X, y

    def train(self, X, y, test_size=0.2, random_state=42):
        """Train RandomForest and set scaler/encoders"""
        if len(X) == 0:
            raise ValueError("Empty X passed to train()")

        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                            random_state=random_state, stratify=y)

        # numeric columns to scale
        numeric_cols = [c for c in ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_FAM_MEMBERS'] if c in X.columns]

        # Fit scaler on training data
        self.scaler = StandardScaler()
        if len(numeric_cols) > 0:
            X_train[numeric_cols] = self.scaler.fit_transform(X_train[numeric_cols])
            X_test[numeric_cols] = self.scaler.transform(X_test[numeric_cols])

        # train Random Forest
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                            random_state=random_state, class_weight='balanced')
        self.model.fit(X_train, y_train)

        # evaluate
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Model accuracy: {acc:.4f}")
        print("Classification report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        try:
            print("ROC AUC:", roc_auc_score(y_test, self.model.predict_proba(X_test)[:,1]))
        except Exception:
            pass
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))
        return acc

    def save(self, filepath='credit_card_model.pkl'):
        data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_cols': self.feature_cols,
            'modes': self.modes
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print("Saved model to", filepath)

    def load(self, filepath='credit_card_model.pkl'):
        if not os.path.exists(filepath):
            raise FileNotFoundError(filepath)
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.scaler = data.get('scaler', None)
        self.label_encoders = data.get('label_encoders', {})
        self.feature_cols = data.get('feature_cols', None)
        self.modes = data.get('modes', {})
        print("Loaded model from", filepath)

    def prepare_input_dataframe(self, input_dict):
        """Turn a dictionary into X DataFrame aligned with self.feature_cols"""
        if self.feature_cols is None:
            raise ValueError("feature_cols is not set. Train or load a model first.")

        # defaults used if user omits fields
        default_vals = {
            'CODE_GENDER': 'M',
            'FLAG_OWN_CAR': 'N',
            'FLAG_OWN_REALTY': 'N',
            'CNT_CHILDREN': 0,
            'AMT_INCOME_TOTAL': 50000,
            'NAME_INCOME_TYPE': 'Working',
            'NAME_EDUCATION_TYPE': 'Secondary / secondary special',
            'NAME_FAMILY_STATUS': 'Single / not married',
            'NAME_HOUSING_TYPE': 'House / apartment',
            'DAYS_BIRTH': 30*365,   # positive days
            'DAYS_EMPLOYED': 5*365, # positive days
            'FLAG_WORK_PHONE': 0,
            'FLAG_PHONE': 0,
            'FLAG_EMAIL': 0,
            'OCCUPATION_TYPE': 'Unknown',
            'CNT_FAM_MEMBERS': 1
        }
        row = {}
        for col in self.feature_cols:
            val = input_dict.get(col, default_vals.get(col, np.nan))
            row[col] = val

        X = pd.DataFrame([row])

        # encode categorical features using saved label encoders; unseen -> mode or first class
        for col, le in self.label_encoders.items():
            if col in X.columns:
                v = str(X.at[0, col])
                if v in le.classes_:
                    X[col] = le.transform([v])[0]
                else:
                    # prefer mapping to the training mode for that column if available
                    fallback = self.modes.get(col, le.classes_[0])
                    X[col] = le.transform([fallback])[0]

        # scale numeric
        numeric_cols = [c for c in ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_FAM_MEMBERS'] if c in X.columns]
        if self.scaler is not None and len(numeric_cols) > 0:
            X[numeric_cols] = self.scaler.transform(X[numeric_cols])

        # ensure column order
        X = X[self.feature_cols]
        return X

    def predict_from_dict(self, input_dict):
        """Return (prediction, probability_array) where prediction is 0 or 1"""
        if self.model is None:
            raise ValueError("Model not trained/loaded.")
        X = self.prepare_input_dataframe(input_dict)
        pred = self.model.predict(X)[0]
        proba = None
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
        return pred, proba


# ---------- helper to train and save with optional balancing ----------
def train_and_save_default(app_csv='application_record.csv', credit_csv='credit_record.csv',
                           sample_size=20000, outpath='credit_card_model.pkl',
                           balance_method='undersample'):
    """
    balance_method: one of {'undersample', 'smote', None}
    - 'undersample': downsample majority class (approved) to match minority
    - 'smote': use SMOTENC to synthesize minority samples (works on encoded data)
    - None: train on original data
    """
    mdl = CreditCardModel()
    merged_df = mdl.load_and_preprocess_data(app_csv, credit_csv, sample_size=sample_size)

    print("\nClass distribution before balancing:")
    print(merged_df['TARGET'].value_counts(), "\n")
    if balance_method == 'undersample':
        # separate
        approved = merged_df[merged_df['TARGET'] == 1]
        not_approved = merged_df[merged_df['TARGET'] == 0]
        if len(not_approved) == 0:
            raise ValueError("No minority class examples found; cannot undersample.")
        approved_down = resample(
            approved,
            replace=False,
            n_samples=len(not_approved),
            random_state=42
        )
        balanced_df = pd.concat([approved_down, not_approved]).sample(frac=1, random_state=42).reset_index(drop=True)
        print("After undersampling:")
        print(balanced_df['TARGET'].value_counts(), "\n")
        X, y = mdl.preprocess_features(balanced_df)
        mdl.train(X, y)
    elif balance_method == 'smote':
        # Preprocess (label-encode) first, then use SMOTENC
        X, y = mdl.preprocess_features(merged_df)
        # find indices of categorical columns in X
        cat_cols = [c for c in mdl.label_encoders.keys() if c in X.columns]
        cat_idxs = [X.columns.get_loc(c) for c in cat_cols]
        if len(cat_idxs) == 0:
            # fallback to standard SMOTE not SMOTENC
            from imblearn.over_sampling import SMOTE as SMOTE_plain
            sm = SMOTE_plain(random_state=42)
        else:
            sm = SMOTENC(categorical_features=cat_idxs, random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        print("After SMOTE/SMOTENC: ", np.bincount(y_res))
        mdl.train(X_res, y_res)
    else:
        # no balancing
        X, y = mdl.preprocess_features(merged_df)
        mdl.train(X, y)

    mdl.save(outpath)
    return mdl

# Create synthetic data to supplement the real dataset
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle

class SyntheticDataModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_cols = None

    def create_synthetic_dataset(self, real_df, n_synthetic=5000):
        """Create a synthetic dataset that follows realistic patterns"""
        print("Creating synthetic dataset with realistic approval patterns...")

        synthetic_data = []

        # Define realistic patterns for approval/rejection
        for i in range(n_synthetic):
            # Base case - random but realistic distributions
            age = np.random.randint(20, 65)
            income_base = np.random.lognormal(10.5, 0.4)  # Log-normal distribution
            children = np.random.poisson(0.7)  # Most have 0-2 children
            employment = np.random.randint(0, 20)  # 0-20 years

            # Education level (encoded)
            education_options = ['Higher education', 'Secondary / secondary special',
                               'Incomplete higher', 'Lower secondary', 'Academic degree']
            education = np.random.choice(education_options, p=[0.3, 0.4, 0.15, 0.1, 0.05])

            # Occupation (encoded)
            occupation_options = ['Managers', 'Core staff', 'Sales staff', 'Accountants',
                                'Laborers', 'Drivers', 'IT staff', 'Medicine staff', 'Unknown']
            occupation = np.random.choice(occupation_options, p=[0.1, 0.2, 0.15, 0.1, 0.15, 0.1, 0.05, 0.05, 0.1])

            # Create features with realistic correlations
            if education == 'Higher education':
                income = income_base * 1.5
                occupation_prob = [0.3, 0.2, 0.1, 0.15, 0.05, 0.05, 0.1, 0.05, 0.0]  # More professional
                occupation = np.random.choice(occupation_options, p=occupation_prob)
            elif education == 'Lower secondary':
                income = income_base * 0.7
                occupation_prob = [0.02, 0.1, 0.1, 0.05, 0.3, 0.2, 0.01, 0.02, 0.2]  # More laborers
                occupation = np.random.choice(occupation_options, p=occupation_prob)
            else:
                income = income_base

            # Adjust income based on occupation
            if occupation in ['Managers', 'IT staff', 'Medicine staff', 'Accountants']:
                income *= 1.3
            elif occupation in ['Laborers', 'Drivers']:
                income *= 0.8

            # Calculate approval probability based on realistic factors
            approval_score = 0

            # Income factor
            if income > 80000:
                approval_score += 3
            elif income > 50000:
                approval_score += 2
            elif income > 30000:
                approval_score += 1
            elif income < 20000:
                approval_score -= 2

            # Employment stability
            if employment > 5:
                approval_score += 2
            elif employment > 2:
                approval_score += 1
            elif employment < 1:
                approval_score -= 1

            # Education factor
            if education == 'Higher education':
                approval_score += 2
            elif education == 'Academic degree':
                approval_score += 3
            elif education == 'Lower secondary':
                approval_score -= 1

            # Family situation
            if children > 3:
                approval_score -= 1

            # Age factor (middle age is best)
            if 30 <= age <= 50:
                approval_score += 1
            elif age < 25:
                approval_score -= 1

            # Convert score to probability
            approval_prob = 1 / (1 + np.exp(-approval_score * 0.5))

            # Determine final approval (with some randomness)
            if np.random.random() < approval_prob:
                target = 1  # Approved
            else:
                target = 0  # Rejected

            # Create the synthetic record
            record = {
                'CODE_GENDER': np.random.choice(['M', 'F']),
                'FLAG_OWN_CAR': np.random.choice(['Y', 'N'], p=[0.6, 0.4]),
                'FLAG_OWN_REALTY': np.random.choice(['Y', 'N'], p=[0.7, 0.3]),
                'CNT_CHILDREN': children,
                'AMT_INCOME_TOTAL': max(10000, min(300000, income)),
                'NAME_INCOME_TYPE': np.random.choice(['Working', 'Commercial associate', 'State servant'], p=[0.7, 0.2, 0.1]),
                'NAME_EDUCATION_TYPE': education,
                'NAME_FAMILY_STATUS': np.random.choice(['Married', 'Single / not married', 'Civil marriage'], p=[0.5, 0.3, 0.2]),
                'NAME_HOUSING_TYPE': np.random.choice(['House / apartment', 'Rented apartment', 'With parents'], p=[0.6, 0.3, 0.1]),
                'DAYS_BIRTH': -age * 365,
                'DAYS_EMPLOYED': -employment * 365,
                'FLAG_WORK_PHONE': np.random.choice([1, 0], p=[0.6, 0.4]),
                'FLAG_PHONE': np.random.choice([1, 0], p=[0.8, 0.2]),
                'FLAG_EMAIL': np.random.choice([1, 0], p=[0.7, 0.3]),
                'OCCUPATION_TYPE': occupation,
                'CNT_FAM_MEMBERS': max(1, children + np.random.poisson(0.5)),
                'TARGET': target
            }

            synthetic_data.append(record)

        synthetic_df = pd.DataFrame(synthetic_data)
        print(f"Created synthetic dataset: {len(synthetic_df)} records")
        print(f"Synthetic target distribution: {synthetic_df['TARGET'].value_counts()}")

        return synthetic_df

    def combine_real_synthetic(self, real_df, synthetic_df, real_weight=0.7):
        """Combine real and synthetic data"""
        # Sample from both datasets
        n_real = int(len(real_df) * real_weight)
        n_synthetic = int(len(synthetic_df) * (1 - real_weight))

        real_sample = real_df.sample(n=min(n_real, len(real_df)), random_state=42)
        synthetic_sample = synthetic_df.sample(n=min(n_synthetic, len(synthetic_df)), random_state=42)

        combined_df = pd.concat([real_sample, synthetic_sample], ignore_index=True)
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Combined dataset: {len(combined_df)} records")
        print(f"Combined target distribution: {combined_df['TARGET'].value_counts()}")

        return combined_df

    def preprocess_features(self, df):
        """Preprocess features for training"""
        df_processed = df.copy()

        # Drop ID if present
        if 'ID' in df_processed.columns:
            df_processed = df_processed.drop('ID', axis=1)

        # Handle categorical variables
        categorical_cols = [
            'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
            'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
            'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE'
        ]

        for col in categorical_cols:
            if col in df_processed.columns:
                df_processed[col] = df_processed[col].fillna('Unknown').astype(str)
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col])
                self.label_encoders[col] = le

        # Handle numerical features
        if 'DAYS_BIRTH' in df_processed.columns:
            df_processed['DAYS_BIRTH'] = abs(df_processed['DAYS_BIRTH'])

        if 'DAYS_EMPLOYED' in df_processed.columns:
            df_processed['DAYS_EMPLOYED'] = df_processed['DAYS_EMPLOYED'].apply(
                lambda x: np.nan if x > 0 else abs(x)
            )
            df_processed['DAYS_EMPLOYED'].fillna(df_processed['DAYS_EMPLOYED'].median(), inplace=True)

        # Fill missing values
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[numeric_cols] = df_processed[numeric_cols].fillna(df_processed[numeric_cols].median())

        # Select features
        feature_cols = [
            'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
            'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
            'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'DAYS_BIRTH',
            'DAYS_EMPLOYED', 'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL',
            'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS'
        ]

        feature_cols = [col for col in feature_cols if col in df_processed.columns]
        self.feature_cols = feature_cols

        X = df_processed[feature_cols]
        y = df_processed['TARGET']

        return X, y

    def train(self, X, y, test_size=0.2):
        """Train the model"""
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Scale numerical features
        numeric_cols = [c for c in ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH',
                                   'DAYS_EMPLOYED', 'CNT_FAM_MEMBERS'] if c in X.columns]

        self.scaler = StandardScaler()
        if len(numeric_cols) > 0:
            X_train[numeric_cols] = self.scaler.fit_transform(X_train[numeric_cols])
            X_test[numeric_cols] = self.scaler.transform(X_test[numeric_cols])

        # Train Random Forest with better parameters
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42
        )

        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        print(f"Model accuracy: {acc:.4f}")
        print(f"ROC AUC: {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['REJECTED', 'APPROVED']))

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\nTop 10 Feature Importances:")
        print(feature_importance.head(10))

        return acc, auc

    def save(self, filepath='synthetic_credit_model.pkl'):
        """Save the model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_cols': self.feature_cols
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")

    def load(self, filepath='synthetic_credit_model.pkl'):
        """Load the model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_cols = model_data['feature_cols']
        print(f"Model loaded from {filepath}")

    def predict_from_dict(self, input_dict):
        """Predict from input dictionary"""
        if self.model is None:
            raise ValueError("Model not trained/loaded.")

        # Create DataFrame from input
        row = {}
        for col in self.feature_cols:
            if col in input_dict:
                row[col] = input_dict[col]
            else:
                # Default values
                defaults = {
                    'CODE_GENDER': 'M',
                    'FLAG_OWN_CAR': 'N',
                    'FLAG_OWN_REALTY': 'N',
                    'CNT_CHILDREN': 0,
                    'AMT_INCOME_TOTAL': 50000,
                    'NAME_INCOME_TYPE': 'Working',
                    'NAME_EDUCATION_TYPE': 'Secondary / secondary special',
                    'NAME_FAMILY_STATUS': 'Single / not married',
                    'NAME_HOUSING_TYPE': 'House / apartment',
                    'DAYS_BIRTH': 30 * 365,
                    'DAYS_EMPLOYED': 5 * 365,
                    'FLAG_WORK_PHONE': 0,
                    'FLAG_PHONE': 0,
                    'FLAG_EMAIL': 0,
                    'OCCUPATION_TYPE': 'Unknown',
                    'CNT_FAM_MEMBERS': 1
                }
                row[col] = defaults.get(col, 0)

        X = pd.DataFrame([row])

        # Encode categorical variables
        for col, le in self.label_encoders.items():
            if col in X.columns:
                try:
                    X[col] = le.transform(X[col].astype(str))
                except:
                    # If unknown label, use the first class
                    X[col] = le.transform([le.classes_[0]])[0]

        # Scale numerical features
        numeric_cols = [c for c in ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH',
                                   'DAYS_EMPLOYED', 'CNT_FAM_MEMBERS'] if c in X.columns]

        if self.scaler is not None and len(numeric_cols) > 0:
            X[numeric_cols] = self.scaler.transform(X[numeric_cols])

        # Ensure correct column order
        X = X[self.feature_cols]

        # Predict
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]

        return pred, proba

# Train with synthetic + real data
def train_synthetic_model():
    print("Training model with synthetic + real data...")

    # Load real data
    real_model = CreditCardModel()
    real_df = real_model.load_and_preprocess_data(
        APP_CSV,
        CREDIT_CSV,
        sample_size=10000
    )

    # Create synthetic model
    synth_model = SyntheticDataModel()

    # Create synthetic data
    synthetic_df = synth_model.create_synthetic_dataset(real_df, n_synthetic=10000)

    # Combine real and synthetic data
    combined_df = synth_model.combine_real_synthetic(real_df, synthetic_df, real_weight=0.5)

    # Preprocess and train
    X, y = synth_model.preprocess_features(combined_df)
    synth_model.train(X, y)

    # Save the model
    synth_model.save(MODEL_PATH)

    return synth_model

# Train the synthetic model

if __name__ == "__main__":
    print("Starting model training...\n")
    train_synthetic_model()
    print("\nTraining finished!")
    print(f"Model saved at: {MODEL_PATH}")
