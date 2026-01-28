"""
Helper script to run different components of the HDFS ML Pipeline
This script provides a convenient way to execute EDA, PySpark ML, or Airflow tasks
"""

import argparse
import sys
import os

def run_eda():
    """Run Exploratory Data Analysis"""
    print("Running EDA Analysis...")
    from eda_analysis import HDFSEdaAnalyzer
    
    analyzer = HDFSEdaAnalyzer("hdfs_features.csv")
    analyzer.run_full_eda()
    print("\nEDA completed successfully!")

def run_pyspark_ml(model_type="random_forest"):
    """Run PySpark ML model"""
    print(f"Running PySpark ML with {model_type} model...")
    from pyspark_ml_model import HDFSMLModel
    
    ml_model = HDFSMLModel("hdfs_features.csv")
    metrics = ml_model.run_full_pipeline(model_type=model_type)
    
    print("\n" + "="*60)
    print("FINAL METRICS:")
    print("="*60)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("\nPySpark ML completed successfully!")

def check_dependencies():
    """Check if required dependencies are installed"""
    print("Checking dependencies...")
    
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'sklearn': 'scikit-learn',
        'pyspark': 'pyspark',
    }
    
    missing = []
    for module, package in required_packages.items():
        try:
            __import__(module)
            print(f"✓ {package} installed")
        except ImportError:
            print(f"✗ {package} NOT installed")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install them using: pip install -r requirements.txt")
        return False
    
    print("\nAll dependencies are installed!")
    return True

def main():
    parser = argparse.ArgumentParser(
        description='HDFS ML Pipeline Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --eda                    # Run EDA only
  python run_pipeline.py --pyspark                # Run PySpark ML (Random Forest)
  python run_pipeline.py --pyspark --model gbt    # Run PySpark ML (Gradient Boosting)
  python run_pipeline.py --check-deps             # Check dependencies
  python run_pipeline.py --all                    # Run EDA and PySpark ML
        """
    )
    
    parser.add_argument('--eda', action='store_true',
                       help='Run Exploratory Data Analysis')
    parser.add_argument('--pyspark', action='store_true',
                       help='Run PySpark ML model')
    parser.add_argument('--model', type=str, default='random_forest',
                       choices=['random_forest', 'gbt', 'logistic_regression'],
                       help='Model type for PySpark (default: random_forest)')
    parser.add_argument('--check-deps', action='store_true',
                       help='Check if all dependencies are installed')
    parser.add_argument('--all', action='store_true',
                       help='Run both EDA and PySpark ML')
    
    args = parser.parse_args()
    
    # Check if CSV file exists
    if not os.path.exists("hdfs_features.csv"):
        print("ERROR: hdfs_features.csv not found in current directory!")
        print("Please ensure the CSV file is in the project root.")
        sys.exit(1)
    
    # Check dependencies
    if args.check_deps:
        success = check_dependencies()
        sys.exit(0 if success else 1)
    
    # Run requested components
    if args.all:
        run_eda()
        print("\n" + "="*60 + "\n")
        run_pyspark_ml(args.model)
    elif args.eda:
        run_eda()
    elif args.pyspark:
        run_pyspark_ml(args.model)
    else:
        parser.print_help()
        print("\nNo action specified. Use --help for usage information.")

if __name__ == "__main__":
    main()
