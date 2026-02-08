"""
Script to run training experiments from YAML config files sequentially.

Usage:
    python run_configs.py --config_file configs/run_configs.yaml
    python run_configs.py --config_file configs/run_configs.yaml --dry_run  # Preview commands without running
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Try to import yaml, but it's optional
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def parse_yaml_config(config_path):
    """Parse a YAML config file and return a dictionary of parameters."""
    config = {}
    
    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            # Parse key: value pairs
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # Handle different value types
                if value == '' or value == 'null':
                    config[key] = None
                elif value.lower() == 'true':
                    config[key] = True
                elif value.lower() == 'false':
                    config[key] = False
                elif value.replace('.', '').replace('-', '').isdigit():
                    # Try to parse as number
                    try:
                        if '.' in value:
                            config[key] = float(value)
                        else:
                            config[key] = int(value)
                    except ValueError:
                        config[key] = value
                else:
                    config[key] = value
    
    return config


def get_python_executable():
    """
    Return the Python executable to use for subprocess calls.

    Preference is to use the *current* interpreter (sys.executable) so that if the
    user runs this script with `python3` (or within a venv), child processes use
    the same Python as well.
    """
    if sys.executable:
        return str(Path(sys.executable))

    # Extremely rare fallback (embedded interpreters, etc.)
    return "python3" if sys.version_info[0] >= 3 else "python"


def build_command(config_dict, script_path='train.py'):
    """Build command-line arguments from config dictionary."""
    cmd = [get_python_executable(), script_path]
    
    # Boolean flags that need special handling
    boolean_flags = ['autoaug', 'cutout', 'pretrained', 'bcl_in_moo', 'progressive']
    
    for key, value in config_dict.items():
        # Skip None values (optional arguments)
        if value is None:
            continue
        
        # Handle boolean flags - only add flag if True
        if key in boolean_flags:
            if value is True:
                cmd.append(f'--{key}')
            # If False, don't add the flag (default behavior)
        else:
            # Regular arguments - skip empty strings too
            if value == '':
                continue
            cmd.append(f'--{key}')
            cmd.append(str(value))
    
    return cmd


def run_experiment(config_path, dry_run=False, script_path='train.py'):
    """Run a single experiment from a config file."""
    print(f"\n{'='*80}")
    print(f"Running experiment: {config_path}")
    print(f"{'='*80}")
    
    # Parse config
    config = parse_yaml_config(config_path)

    # Allow runtime override of GPU selection (useful when running many configs)
    if 'gpu_id' in globals() and globals()['gpu_id'] is not None:
        config['gpu_id'] = globals()['gpu_id']

    # Allow runtime override of dataloader workers (useful when running many configs)
    if 'num_workers' in globals() and globals()['num_workers'] is not None:
        config['num_workers'] = globals()['num_workers']
    
    # Build command
    cmd = build_command(config, script_path)
    
    print(f"Command: {' '.join(cmd)}")
    print()
    
    if dry_run:
        print("[DRY RUN] Would execute the above command")
        return 0
    
    # Run the command
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n[SUCCESS] Experiment completed successfully: {config_path}")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\n[FAILED] Experiment failed: {config_path}")
        print(f"Error: {e}")
        return e.returncode
    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] Experiment interrupted by user: {config_path}")
        return 130


def main():
    parser = argparse.ArgumentParser(
        description='Run training experiments from YAML config files sequentially'
    )
    parser.add_argument(
        '--config_file',
        type=str,
        default='configs/run_configs.yaml',
        help='Path to YAML file containing list of config paths'
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Preview commands without executing them'
    )
    parser.add_argument(
        '--script',
        type=str,
        default='train.py',
        help='Path to training script (default: train.py)'
    )
    parser.add_argument(
        '--stop_on_error',
        action='store_true',
        help='Stop execution if an experiment fails'
    )
    parser.add_argument(
        '--gpu_id', '--gpu',
        type=int,
        default=None,
        help='CUDA GPU id to use for ALL experiments (e.g. 0). Use -1 for CPU. '
             'If omitted, uses each config (or training script default).'
    )
    parser.add_argument(
        '--num_workers', '--workers',
        type=int,
        default=None,
        help='Dataloader workers to use for ALL experiments (e.g. 4). '
             'If omitted, uses each config (or training script default).'
    )
    parser.add_argument(
        '--experiment_index',
        type=int,
        default=None,
        metavar='N',
        help='Run only the N-th experiment (1-based). If omitted, run all experiments.'
    )
    
    args = parser.parse_args()

    # Store CLI override globally so run_experiment can apply it without changing its signature.
    # (Keeps backward-compatibility for external callers.)
    global gpu_id
    gpu_id = args.gpu_id
    global num_workers
    num_workers = args.num_workers
    
    # Load experiment list
    if not os.path.exists(args.config_file):
        print(f"Error: Config file not found: {args.config_file}")
        sys.exit(1)
    
    with open(args.config_file, 'r') as f:
        try:
            # Try to use yaml library if available
            if HAS_YAML:
                data = yaml.safe_load(f)
            else:
                # Fallback: simple YAML parsing
                print("Note: PyYAML not installed, using simple parser")
                data = {'experiments': []}
                f.seek(0)
                current_exp = None
                for line in f:
                    line = line.strip()
                    if line.startswith('- name:'):
                        name = line.split(':', 1)[1].strip().strip('"\'')
                        current_exp = {'name': name}
                        data['experiments'].append(current_exp)
                    elif line.startswith('  config_path:') or line.startswith('config_path:'):
                        path = line.split(':', 1)[1].strip().strip('"\'')
                        if current_exp is not None:
                            current_exp['config_path'] = path
        except Exception as e:
            print(f"Error parsing YAML file: {e}")
            sys.exit(1)
    
    experiments = data.get('experiments', [])
    
    if not experiments:
        print("No experiments found in config file")
        sys.exit(1)
    
    print(f"Found {len(experiments)} experiment(s) to run")
    if args.dry_run:
        print("DRY RUN MODE - No experiments will be executed")
    print()
    
    # Optionally restrict to a single experiment (1-based index)
    if args.experiment_index is not None:
        idx = args.experiment_index
        if idx < 1 or idx > len(experiments):
            print(f"Error: --experiment_index {idx} out of range (1 to {len(experiments)})")
            sys.exit(1)
        experiments = [experiments[idx - 1]]
        print(f"Running only experiment index {idx}")
    
    # Run experiments sequentially
    results = []
    for i, exp in enumerate(experiments, 1):
        config_path = exp.get('config_path', '')
        name = exp.get('name', f'Experiment {i}')
        
        if not config_path:
            print(f"Warning: No config_path for experiment {i}, skipping")
            continue
        
        # Resolve relative paths
        if not os.path.isabs(config_path):
            # Get project root (directory containing train.py)
            script_dir = os.path.dirname(os.path.abspath(args.script))
            # If path starts with 'configs/', resolve from project root
            if config_path.startswith('configs/'):
                config_path = os.path.join(script_dir, config_path)
            else:
                # Relative to config file location
                config_file_dir = os.path.dirname(os.path.abspath(args.config_file))
                config_path = os.path.join(config_file_dir, config_path)
            config_path = os.path.normpath(config_path)
        
        if not os.path.exists(config_path):
            print(f"Error: Config file not found: {config_path}")
            if args.stop_on_error:
                sys.exit(1)
            continue
        
        print(f"\n[{i}/{len(experiments)}] {name}")
        returncode = run_experiment(config_path, dry_run=args.dry_run, script_path=args.script)
        results.append((name, returncode))
        
        if returncode != 0 and args.stop_on_error:
            print(f"\nStopping due to error in experiment: {name}")
            break
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    for name, returncode in results:
        status = "[SUCCESS]" if returncode == 0 else "[FAILED]"
        print(f"{status}: {name}")
    
    successful = sum(1 for _, rc in results if rc == 0)
    total = len(results)
    print(f"\nCompleted: {successful}/{total} experiments successfully")
    
    if successful < total:
        sys.exit(1)


if __name__ == '__main__':
    main()
