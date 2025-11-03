import argparse
import os
import sys
import subprocess
import tempfile
import yaml
from datetime import datetime
import json
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def run_mergekit(config_dict: dict):
    logging.info('Running mergekit...')
    merge_section = config_dict.get('merge', {}) or {}

    output_dir = merge_section.get('output_model_dir')
    if not output_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.abspath(os.path.join('merged_models', f'merged_{timestamp}'))
    os.makedirs(output_dir, exist_ok=True)

    config_file_path = merge_section.get('config_path')
    inline_config = merge_section.get('config')

    if config_file_path and inline_config:
        raise ValueError('Provide either merge.config_path or merge.config, not both')

    if not config_file_path and not inline_config:
        raise ValueError('Missing merge configuration. Provide merge.config_path or merge.config')

    if inline_config:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as tf:
            yaml.safe_dump(inline_config, tf)
            config_file_path = tf.name

    merge_config_dict = yaml.safe_load(open(config_file_path, 'r'))
    
    cmd = ['mergekit-yaml', config_file_path, output_dir]

    extra_args = merge_section.get('extra_args', [])
    if isinstance(extra_args, list):
        for arg in extra_args:
            if isinstance(arg, dict):
                # Handle key-value pairs like out_shard_size: 2B
                for key, value in arg.items():
                    cmd.extend([f'--{key}', str(value)])
            elif isinstance(arg, str):
                # Handle boolean flags like cuda, allow-crimes
                cmd.append(f'--{arg}')

    logging.info(f'Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)
    logging.info('Merging completed')
    
    return output_dir, merge_config_dict


def run_lm_eval(config_dict: dict, merge_config_dict: dict = None):
    logging.info('Running lm_eval...')
    eval_section = config_dict.get('evaluate', {}) or {}

    config = eval_section.get('config', {}) or {}

    model = config.get('model')
    tasks = config.get('tasks')
    
    if isinstance(tasks, list):
        tasks_arg = ','.join(tasks)
    else:
        tasks_arg = tasks
    
    if not tasks_arg:
        raise ValueError('evaluate.config.tasks is required (string or list)')
    
    if not model:
        raise ValueError('evaluate.config.model is required')

    model_args_map = {}
    model_args_list = config.get('model_args', [])
    for arg_dict in model_args_list:
        if isinstance(arg_dict, dict):
            model_args_map.update(arg_dict)
    
    model_args_items = [f'{k}={v}' for k, v in model_args_map.items()]
    model_args_arg = ','.join(model_args_items)

    cmd = ['lm_eval', '--model', model, '--tasks', tasks_arg, '--model_args', model_args_arg]

    num_fewshot = config.get('num_fewshot')
    if num_fewshot is not None:
        cmd.extend(['--num_fewshot', str(num_fewshot)])

    gen_kwargs = {}
    gen_kwargs_list = config.get('gen_kwargs', [])
    for arg_dict in gen_kwargs_list:
        if isinstance(arg_dict, dict):
            gen_kwargs.update(arg_dict)
    if gen_kwargs:
        gen_kwargs_items = [f'{k}={v}' for k, v in gen_kwargs.items()]
        gen_kwargs_arg = ','.join(gen_kwargs_items)
        cmd.extend(['--gen_kwargs', gen_kwargs_arg])

    device = config.get('device')
    if device:
        cmd.extend(['--device', device])

    batch_size = config.get('batch_size')
    if batch_size is not None:
        cmd.extend(['--batch_size', str(batch_size)])

    max_batch_size = config.get('max_batch_size')
    if max_batch_size is not None:
        cmd.extend(['--max_batch_size', str(max_batch_size)])

    output_path = config.get('output_path')
    if output_path:
        cmd.extend(['--output_path', output_path])

    if config.get('log_samples', False):
        cmd.append('--log_samples')

    limit = config.get('limit')
    if limit is not None:
        cmd.extend(['--limit', str(limit)])

    cache_path = config.get('use_cache')
    if cache_path:
        cmd.extend(['--use_cache', cache_path])

    cache_requests = config.get('cache_requests')
    if cache_requests:
        cmd.extend(['--cache_requests', str(cache_requests).lower()])

    if config.get('check_integrity', False):
        cmd.append('--check_integrity')

    if config.get('write_out', False):
        cmd.append('--write_out')

    if config.get('show_config', False):
        cmd.append('--show_config')

    include_path = config.get('include_path')
    if include_path:
        cmd.extend(['--include_path', include_path])

    system_instruction = config.get('system_instruction')
    if system_instruction:
        cmd.extend(['--system_instruction', system_instruction])

    chat_template = config.get('apply_chat_template')
    if chat_template:
        if isinstance(chat_template, bool):
            cmd.append('--apply_chat_template')
        else:
            cmd.extend(['--apply_chat_template', chat_template])

    if config.get('fewshot_as_multiturn', False):
        cmd.append('--fewshot_as_multiturn')

    if config.get('predict_only', False):
        cmd.append('--predict_only')

    seed_config = config.get('seed', {})
    if isinstance(seed_config, list):
        seed_values = []
        for i in range(3):
            if i < len(seed_config):
                val = seed_config[i]
                if val is None:
                    seed_values.append('None')
                else:
                    seed_values.append(str(val))
            else:
                seed_values.append('None')
        seed_str = ','.join(seed_values)
        cmd.extend(['--seed', seed_str])
    elif seed_config:
        cmd.extend(['--seed', str(seed_config)])

    wandb_log_args = []
    wandb_args = {}
    wandb_args_list = config.get('wandb_args', [])
    for arg_dict in wandb_args_list:
        if isinstance(arg_dict, dict):
            wandb_args.update(arg_dict)
    if wandb_args:
        for key, value in wandb_args.items():
            wandb_log_args.append(f'{key}={value}')
    cmd.extend(['--wandb_args', ','.join(wandb_log_args)])

    hf_hub_log_args = []
    hf_hub_args = {}
    hf_hub_args_list = config.get('hf_hub_log_args', [])
    for arg_dict in hf_hub_args_list:
        if isinstance(arg_dict, dict):
            hf_hub_args.update(arg_dict)
    if hf_hub_args:
        for key, value in hf_hub_args.items():
            hf_hub_log_args.append(f'{key}={value}')
    cmd.extend(['--hf_hub_log_args', ','.join(hf_hub_log_args)])
    
    all_metadata = {}

    user_metadata = config.get('metadata', {})
    
    if merge_config_dict:
        all_metadata['merge_config'] = merge_config_dict    
    
    if user_metadata:
        all_metadata['user_metadata'] = user_metadata
    
    if all_metadata:
        cmd.extend(['--metadata', str(json.dumps(all_metadata))])

    logging.info(f'Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)
    logging.info('lm_eval completed')

def cleanup_merged_models(merged_model_path: str):
    subprocess.run(['rm', '-rf', merged_model_path])

def main():
    try:
        parser = argparse.ArgumentParser(description='mergekit + lm-eval-harness runner')
        parser.add_argument('config_path', help='Path to YAML config')
        args = parser.parse_args()

        config_path = os.path.abspath(args.config_path)
        if not os.path.exists(config_path):
            logging.error(f'Config not found: {config_path}')
            return 1

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        if config.get('merge') and config.get('evaluate'):
            logging.info('merge and evaluation sections found in config, running merge and evaluation')
            merged_output_dir, merge_config_dict = run_mergekit(config)
            run_lm_eval(config, merge_config_dict)
            logging.info(f'Cleaning up merged model from {merged_output_dir}')
            cleanup_merged_models(merged_output_dir)
            logging.info(f'Merged model from {merged_output_dir} cleaned up')
        elif config.get('merge') and not config.get('evaluate'):
            logging.info('merge section found in config, running merge only')
            merged_output_dir, merge_config_dict = run_mergekit(config)
        elif not config.get('merge') and config.get('evaluate'):
            logging.info('evaluation section found in config, running evaluation only')
            run_lm_eval(config)
        elif not config.get('merge') and not config.get('evaluate'):
            logging.info('no merge or evaluation section found in config, skipping merge and evaluation')
            return 1
        
        return 0  # Success
        
    except Exception as e:
        logging.error(f'An error occurred: {str(e)}')
        return 1  # Error


if __name__ == '__main__':
    sys.exit(main()) 