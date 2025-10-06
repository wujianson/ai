"""
maintrain.py
主训练系统 - 自动化训练流程，智能管理模型和数据集版本
"""

import os
import glob
import json
import pickle
import shutil
from datetime import datetime
import gai
import train as et

class MainTrainingManager:
    """主训练管理器 - 自动化训练流程和版本管理"""
    
    def __init__(self):
        self.current_iteration = 0
        self.training_history = []
        self.ensure_directories()
    
    def ensure_directories(self):
        """确保所有必要的目录存在"""
        for directory in [gai.MODEL_SAVE_DIR, gai.DATA_SAVE_DIR, gai.CONFIG_SAVE_DIR, "backups"]:
            if not os.path.exists(directory):
                os.makedirs(directory)
    
    def get_current_timestamp(self):
        """获取当前时间戳"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def find_latest_files(self, pattern):
        """找到匹配模式的最新文件"""
        files = glob.glob(pattern)
        if not files:
            return []
        # 按修改时间排序，返回最新的文件
        return sorted(files, key=os.path.getmtime, reverse=True)
    
    def backup_and_clean_old_files(self, keep_count=1):
        """备份并清理旧文件，只保留指定数量的最新文件"""
        timestamp = self.get_current_timestamp()
        
        # 定义要清理的文件模式
        file_patterns = [
            f"{gai.MODEL_SAVE_DIR}/*.pkl",
            f"{gai.DATA_SAVE_DIR}/*.json", 
            f"{gai.CONFIG_SAVE_DIR}/*.json"
        ]
        
        cleaned_files = []
        
        for pattern in file_patterns:
            files = self.find_latest_files(pattern)
            
            # 保留最新的 keep_count 个文件，其他的备份并删除
            if len(files) > keep_count:
                files_to_clean = files[keep_count:]
                
                for file_path in files_to_clean:
                    # 创建备份
                    filename = os.path.basename(file_path)
                    backup_dir = f"backups/{timestamp}"
                    if not os.path.exists(backup_dir):
                        os.makedirs(backup_dir)
                    
                    backup_path = f"{backup_dir}/{filename}"
                    shutil.copy2(file_path, backup_path)
                    
                    # 删除原文件
                    os.remove(file_path)
                    cleaned_files.append(file_path)
                    
                    print(f"已备份并删除: {filename}")
        
        return cleaned_files
    
    def run_gai_training(self, episodes=200, verbose=True):
        """运行基础训练"""
        print("\n" + "="*60)
        print("阶段 1: 运行基础训练 (gai)")
        print("="*60)
        
        trainer = gai.MazeTrainer()
        trainer.initialize_agent()
        trainer.initialize_environment()
        
        success_rate = trainer.train(episodes=episodes, verbose=verbose)
        test_success = trainer.test_agent(test_episodes=10, verbose=verbose)
        
        # 保存基础训练结果
        saved_files = trainer.save_training_data("gai_baseline")
        
        result = {
            'stage': 'gai_baseline',
            'training_success': success_rate,
            'test_success': test_success,
            'episodes': episodes,
            'files': saved_files,
            'timestamp': self.get_current_timestamp()
        }
        
        self.training_history.append(result)
        
        print(f"\n基础训练完成: 训练成功率={success_rate:.2f}, 测试成功率={test_success:.2f}")
        
        return result
    
    def run_enhanced_training(self, iterations=3, episodes_per_iteration=300, 
                            maze_size=None, hole_count=None, verbose=True):
        """运行强化训练"""
        print("\n" + "="*60)
        print("阶段 2: 运行强化训练")
        print("="*60)
        
        trainer = et.EnhancedTrainer()
        
        # 加载最新的基础训练模型
        if not trainer.load_latest_assets():
            print("警告: 未找到现有模型，将从头开始强化训练")
        
        results, files = trainer.enhanced_training_cycle(
            iterations=iterations,
            episodes_per_iteration=episodes_per_iteration,
            maze_size=maze_size,
            hole_count=hole_count,
            use_random_goal=True,
            verbose=verbose
        )
        
        result = {
            'stage': 'enhanced_training',
            'iterations': iterations,
            'episodes_per_iteration': episodes_per_iteration,
            'maze_size': maze_size,
            'hole_count': hole_count,
            'results': results,
            'files': files,
            'final_training_success': results[-1]['training_success'] if results else 0,
            'final_test_success': results[-1]['test_success'] if results else 0,
            'timestamp': self.get_current_timestamp()
        }
        
        self.training_history.append(result)
        
        if results:
            final_result = results[-1]
            print(f"\n强化训练完成: 最终训练成功率={final_result['training_success']:.2f}, "
                  f"最终测试成功率={final_result['test_success']:.2f}")
        
        return result
    
    def run_complete_training_cycle(self, iteration_name=None, config=None):
        """运行完整的训练周期"""
        if config is None:
            config = {
                'gai_episodes': 200,
                'enhanced_iterations': 3,
                'episodes_per_iteration': 300,
                'maze_size': None,
                'hole_count': None,
                'verbose': True,
                'keep_files_count': 1
            }
        
        self.current_iteration += 1
        iteration_id = iteration_name or f"iteration_{self.current_iteration}"
        
        print("\n" + "="*70)
        print(f"开始完整训练周期: {iteration_id}")
        print("="*70)
        
        start_time = datetime.now()
        
        # 清理旧文件
        print("\n步骤 1: 清理旧文件...")
        cleaned_files = self.backup_and_clean_old_files(keep_count=config['keep_files_count'])
        if cleaned_files:
            print(f"已清理 {len(cleaned_files)} 个旧文件")
        else:
            print("无需清理旧文件")
        
        # 运行基础训练
        gai_result = self.run_gai_training(
            episodes=config['gai_episodes'],
            verbose=config['verbose']
        )
        
        # 运行强化训练
        enhanced_result = self.run_enhanced_training(
            iterations=config['enhanced_iterations'],
            episodes_per_iteration=config['episodes_per_iteration'],
            maze_size=config['maze_size'],
            hole_count=config['hole_count'],
            verbose=config['verbose']
        )
        
        # 计算总时间
        total_time = (datetime.now() - start_time).total_seconds()
        
        # 记录完整周期结果
        cycle_result = {
            'iteration': iteration_id,
            'gai_result': gai_result,
            'enhanced_result': enhanced_result,
            'total_time_seconds': total_time,
            'timestamp': self.get_current_timestamp()
        }
        
        # 保存训练历史
        self.save_training_history()
        
        print("\n" + "="*70)
        print(f"完整训练周期完成: {iteration_id}")
        print(f"总耗时: {total_time:.2f} 秒")
        print("="*70)
        
        return cycle_result
    
    def run_multiple_cycles(self, cycles=3, configs=None):
        """运行多个训练周期"""
        if configs is None:
            # 默认配置
            configs = [
                {
                    'gai_episodes': 150,
                    'enhanced_iterations': 2,
                    'episodes_per_iteration': 250,
                    'maze_size': 3,
                    'hole_count': 2,
                    'verbose': True,
                    'keep_files_count': 1
                },
                {
                    'gai_episodes': 200,
                    'enhanced_iterations': 3,
                    'episodes_per_iteration': 300,
                    'maze_size': 4,
                    'hole_count': 3,
                    'verbose': True,
                    'keep_files_count': 1
                },
                {
                    'gai_episodes': 250,
                    'enhanced_iterations': 4,
                    'episodes_per_iteration': 350,
                    'maze_size': 5,
                    'hole_count': 4,
                    'verbose': True,
                    'keep_files_count': 1
                }
            ]
        
        # 如果配置数量少于周期数，重复使用最后一个配置
        while len(configs) < cycles:
            configs.append(configs[-1])
        
        all_results = []
        
        for i in range(cycles):
            cycle_name = f"cycle_{i+1}"
            print(f"\n\n{'#'*80}")
            print(f"训练周期 {i+1}/{cycles}")
            print(f"配置: 迷宫大小={configs[i]['maze_size']}, Hole数量={configs[i]['hole_count']}")
            print(f"{'#'*80}")
            
            result = self.run_complete_training_cycle(
                iteration_name=cycle_name,
                config=configs[i]
            )
            
            all_results.append(result)
        
        # 分析多周期训练结果
        self.analyze_multiple_cycles(all_results)
        
        return all_results
    
    def save_training_history(self):
        """保存训练历史"""
        history_file = f"training_history_{self.get_current_timestamp()}.json"
        
        history_data = {
            'current_iteration': self.current_iteration,
            'training_history': self.training_history,
            'saved_at': self.get_current_timestamp()
        }
        
        with open(history_file, 'w') as f:
            json.dump(history_data, f, indent=2)
        
        print(f"训练历史已保存: {history_file}")
    
    def analyze_multiple_cycles(self, cycle_results):
        """分析多周期训练结果"""
        print("\n" + "="*70)
        print("多周期训练分析")
        print("="*70)
        
        improvements = []
        
        for i, result in enumerate(cycle_results):
            gai_success = result['gai_result']['test_success']
            enhanced_success = result['enhanced_result']['final_test_success']
            improvement = enhanced_success - gai_success
            
            improvements.append(improvement)
            
            print(f"周期 {i+1}:")
            print(f"  基础训练成功率: {gai_success:.3f}")
            print(f"  强化训练成功率: {enhanced_success:.3f}")
            print(f"  改进: {improvement:+.3f}")
            print(f"  耗时: {result['total_time_seconds']:.2f} 秒")
        
        avg_improvement = sum(improvements) / len(improvements) if improvements else 0
        max_improvement = max(improvements) if improvements else 0
        
        print(f"\n总体统计:")
        print(f"  平均改进: {avg_improvement:+.3f}")
        print(f"  最大改进: {max_improvement:+.3f}")
        
        if avg_improvement > 0:
            print("✓ 训练系统有效，强化训练改进了基础训练结果")
        else:
            print("✗ 训练系统需要调整，强化训练未产生明显改进")
    
    def get_training_status(self):
        """获取当前训练状态"""
        latest_model = self.find_latest_files(f"{gai.MODEL_SAVE_DIR}/*.pkl")
        latest_data = self.find_latest_files(f"{gai.DATA_SAVE_DIR}/*.json")
        latest_config = self.find_latest_files(f"{gai.CONFIG_SAVE_DIR}/*.json")
        
        status = {
            'current_iteration': self.current_iteration,
            'latest_model': os.path.basename(latest_model[0]) if latest_model else "无",
            'latest_data': os.path.basename(latest_data[0]) if latest_data else "无",
            'latest_config': os.path.basename(latest_config[0]) if latest_config else "无",
            'total_training_records': len(self.training_history)
        }
        
        return status
    
    def interactive_training_setup(self):
        """交互式训练设置"""
        print("=== 主训练系统配置 ===")
        
        try:
            # 选择训练模式
            print("\n选择训练模式:")
            print("1. 单次完整周期")
            print("2. 多次周期训练")
            print("3. 自定义配置训练")
            
            mode = input("请输入选择 (1-3): ").strip()
            
            if mode == "1":
                # 单次周期
                config = self.get_single_cycle_config()
                result = self.run_complete_training_cycle(config=config)
                return [result]
                
            elif mode == "2":
                # 多次周期
                cycles = int(input("训练周期数 (默认 3): ") or "3")
                configs = self.get_multiple_cycles_config(cycles)
                results = self.run_multiple_cycles(cycles=cycles, configs=configs)
                return results
                
            elif mode == "3":
                # 自定义
                custom_config = self.get_custom_config()
                result = self.run_complete_training_cycle(config=custom_config)
                return [result]
                
            else:
                print("无效选择，使用单次周期默认配置")
                config = self.get_single_cycle_config()
                result = self.run_complete_training_cycle(config=config)
                return [result]
                
        except Exception as e:
            print(f"配置错误: {e}，使用默认配置")
            config = self.get_single_cycle_config()
            result = self.run_complete_training_cycle(config=config)
            return [result]
    
    def get_single_cycle_config(self):
        """获取单周期训练配置"""
        return {
            'gai_episodes': 200,
            'enhanced_iterations': 3,
            'episodes_per_iteration': 300,
            'maze_size': None,
            'hole_count': None,
            'verbose': True,
            'keep_files_count': 1
        }
    
    def get_multiple_cycles_config(self, cycles):
        """获取多周期训练配置"""
        configs = []
        
        for i in range(cycles):
            if i == 0:
                # 第一个周期：简单
                config = {
                    'gai_episodes': 150,
                    'enhanced_iterations': 2,
                    'episodes_per_iteration': 250,
                    'maze_size': 3,
                    'hole_count': 2,
                    'verbose': True,
                    'keep_files_count': 1
                }
            elif i == cycles - 1:
                # 最后一个周期：困难
                config = {
                    'gai_episodes': 250,
                    'enhanced_iterations': 4,
                    'episodes_per_iteration': 350,
                    'maze_size': 5,
                    'hole_count': 4,
                    'verbose': True,
                    'keep_files_count': 1
                }
            else:
                # 中间周期：中等
                config = {
                    'gai_episodes': 200,
                    'enhanced_iterations': 3,
                    'episodes_per_iteration': 300,
                    'maze_size': 4,
                    'hole_count': 3,
                    'verbose': True,
                    'keep_files_count': 1
                }
            
            configs.append(config)
        
        return configs
    
    def get_custom_config(self):
        """获取自定义配置"""
        print("\n自定义训练配置:")
        
        try:
            gai_episodes = int(input(f"基础训练轮次 (默认 200): ") or "200")
            enhanced_iterations = int(input(f"强化训练迭代次数 (默认 3): ") or "3")
            episodes_per_iteration = int(input(f"每次迭代训练轮次 (默认 300): ") or "300")
            
            maze_size_input = input("迷宫大小 (3-5, 默认随机): ").strip()
            maze_size = int(maze_size_input) if maze_size_input else None
            
            hole_count_input = input("Hole数量 (1-5, 默认随机): ").strip()
            hole_count = int(hole_count_input) if hole_count_input else None
            
            keep_files = int(input("保留的文件版本数 (默认 1): ") or "1")
            
            verbose = input("显示详细进度? (y/n, 默认 y): ").strip().lower() != 'n'
            
            return {
                'gai_episodes': gai_episodes,
                'enhanced_iterations': enhanced_iterations,
                'episodes_per_iteration': episodes_per_iteration,
                'maze_size': maze_size,
                'hole_count': hole_count,
                'verbose': verbose,
                'keep_files_count': keep_files
            }
            
        except ValueError as e:
            print(f"输入错误: {e}，使用默认配置")
            return self.get_single_cycle_config()

def main():
    """主函数"""
    print("=== 主训练系统 ===")
    print("自动化训练流程，智能管理模型和数据集版本")
    
    # 创建训练管理器
    manager = MainTrainingManager()
    
    # 显示当前状态
    status = manager.get_training_status()
    print(f"\n当前状态:")
    print(f"  迭代次数: {status['current_iteration']}")
    print(f"  最新模型: {status['latest_model']}")
    print(f"  最新数据: {status['latest_data']}")
    print(f"  训练记录: {status['total_training_records']} 条")
    
    # 运行训练
    results = manager.interactive_training_setup()
    
    # 显示最终状态
    final_status = manager.get_training_status()
    print(f"\n训练完成!")
    print(f"  总迭代次数: {final_status['current_iteration']}")
    print(f"  最新模型: {final_status['latest_model']}")
    print(f"  训练记录: {final_status['total_training_records']} 条")
    
    return manager, results

if __name__ == "__main__":
    import train  # 确保enhanced_training可用
    
    # 运行主训练系统
    manager, results = main()
    
    print("\n" + "="*70)
    print("主训练系统运行完成!")
    print("="*70)
