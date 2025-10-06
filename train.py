"""
enhanced_training.py
强化训练系统 - 基于已有模型和数据集进行迭代强化训练
"""

import os
import glob
import json
import pickle
from datetime import datetime
import gai  # 导入基础框架

class EnhancedTrainer(gai.AdvancedMazeTrainer):
    """强化训练器 - 基于已有模型进行迭代训练"""
    
    def __init__(self):
        super().__init__()
        self.iteration_count = 0
        self.training_iterations = []
    
    def find_latest_file(self, pattern):
        """找到最新的文件"""
        files = glob.glob(pattern)
        if not files:
            return None
        # 按修改时间排序，返回最新的文件
        return max(files, key=os.path.getmtime)
    
    def find_latest_model(self):
        """找到最新的模型文件"""
        return self.find_latest_file(f"{gai.MODEL_SAVE_DIR}/*.pkl")
    
    def find_latest_training_data(self):
        """找到最新的训练数据文件"""
        return self.find_latest_file(f"{gai.DATA_SAVE_DIR}/*.json")
    
    def find_latest_performance_data(self):
        """找到最新的性能数据文件"""
        return self.find_latest_file(f"{gai.DATA_SAVE_DIR}/*performance*.json")
    
    def load_latest_assets(self):
        """加载最新的模型和数据"""
        model_file = self.find_latest_model()
        training_file = self.find_latest_training_data()
        performance_file = self.find_latest_performance_data()
        
        assets_loaded = False
        
        # 加载模型
        if model_file and os.path.exists(model_file):
            if self.agent is None:
                self.initialize_agent()
            if self.agent.load_model(model_file):
                print(f"✓ 已加载模型: {os.path.basename(model_file)}")
                assets_loaded = True
            else:
                print("✗ 模型加载失败")
        
        # 加载训练数据
        if training_file and os.path.exists(training_file):
            if self.training_dataset.load_from_file(training_file):
                print(f"✓ 已加载训练数据: {os.path.basename(training_file)}")
                assets_loaded = True
            else:
                print("✗ 训练数据加载失败")
        
        # 加载性能数据
        if performance_file and os.path.exists(performance_file):
            try:
                with open(performance_file, 'r') as f:
                    self.performance_log = json.load(f)
                print(f"✓ 已加载性能数据: {os.path.basename(performance_file)}")
                assets_loaded = True
            except Exception as e:
                print(f"✗ 性能数据加载失败: {e}")
        
        return assets_loaded
    
    def enhanced_training_cycle(self, iterations=5, episodes_per_iteration=300, 
                              maze_size=None, hole_count=None, 
                              goal_pos=None, use_random_goal=True,
                              verbose=True):
        """强化训练循环"""
        
        if not self.load_latest_assets():
            print("警告: 未找到现有模型或数据，将从头开始训练")
            if self.agent is None:
                self.initialize_agent()
            if self.environment is None:
                self.initialize_environment()
        
        print(f"\n开始强化训练循环...")
        print(f"迭代次数: {iterations}")
        print(f"每次迭代训练轮次: {episodes_per_iteration}")
        print(f"迷宫大小: {maze_size or '随机'}")
        print(f"Hole数量: {hole_count or '随机'}")
        print(f"使用随机目标: {use_random_goal}")
        
        overall_results = []
        
        for iteration in range(iterations):
            print(f"\n{'='*50}")
            print(f"迭代 {iteration + 1}/{iterations}")
            print(f"{'='*50}")
            
            # 设置训练环境参数
            training_config = {
                'maze_size': maze_size,
                'hole_count': hole_count,
                'goal_pos': goal_pos if not use_random_goal else None,
                'use_random_goal': use_random_goal
            }
            
            # 根据配置创建环境
            env_config = {}
            if maze_size:
                env_config['size'] = maze_size
            if not use_random_goal and goal_pos:
                env_config['goal_pos'] = goal_pos
            if hole_count:
                # 随机生成指定数量的holes
                env_config['holes'] = self.generate_holes(hole_count, maze_size or gai.MAX_MAZE_SIZE)
            
            self.initialize_environment(**env_config)
            
            # 调整学习率（随着迭代逐渐降低）
            current_lr = self.agent.learning_rate * (0.8 ** iteration)
            self.agent.learning_rate = max(current_lr, 0.0001)
            
            # 进行训练
            success_rate = self.train_with_optimizations(
                episodes=episodes_per_iteration,
                verbose=verbose,
                save_checkpoints=False
            )
            
            # 测试当前迭代的性能
            test_success = self.test_agent(test_episodes=20, verbose=False)
            
            # 记录迭代结果
            iteration_result = {
                'iteration': iteration + 1,
                'training_success': success_rate,
                'test_success': test_success,
                'learning_rate': self.agent.learning_rate,
                'epsilon': self.agent.epsilon,
                'training_config': training_config,
                'timestamp': datetime.now().isoformat()
            }
            
            overall_results.append(iteration_result)
            self.training_iterations.append(iteration_result)
            
            print(f"\n迭代 {iteration + 1} 完成:")
            print(f"  训练成功率: {success_rate:.2f}")
            print(f"  测试成功率: {test_success:.2f}")
            print(f"  学习率: {self.agent.learning_rate:.6f}")
            print(f"  探索率: {self.agent.epsilon:.3f}")
            
            # 每2次迭代保存一次中间结果
            if (iteration + 1) % 2 == 0:
                self.save_iteration_checkpoint(iteration + 1)
        
        # 保存最终结果
        final_files = self.save_enhanced_training_data(iterations)
        
        # 分析强化训练结果
        self.analyze_enhanced_training()
        
        return overall_results, final_files
    
    def generate_holes(self, hole_count, maze_size):
        """生成指定数量的holes"""
        holes = []
        for _ in range(hole_count):
            hole = (random.randint(0, maze_size-1), random.randint(0, maze_size-1))
            # 确保hole不重复（简单实现）
            while hole in holes:
                hole = (random.randint(0, maze_size-1), random.randint(0, maze_size-1))
            holes.append(hole)
        return holes
    
    def save_iteration_checkpoint(self, iteration, prefix="enhanced_checkpoint"):
        """保存迭代检查点"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_file = f"{gai.MODEL_SAVE_DIR}/{prefix}_iter{iteration}_{timestamp}.pkl"
        self.agent.save_model(model_file)
        
        # 保存迭代数据
        iteration_file = f"{gai.DATA_SAVE_DIR}/{prefix}_iterations_{timestamp}.json"
        with open(iteration_file, 'w') as f:
            json.dump(self.training_iterations, f, indent=2)
        
        print(f"检查点已保存: 迭代 {iteration}, 模型: {os.path.basename(model_file)}")
    
    def save_enhanced_training_data(self, total_iterations, prefix="enhanced_training"):
        """保存强化训练数据"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存训练数据集（包含所有迭代）
        training_file = f"{gai.DATA_SAVE_DIR}/{prefix}_{timestamp}.json"
        self.training_dataset.save_to_file(training_file)
        
        # 保存配置数据集
        config_file = f"{gai.CONFIG_SAVE_DIR}/{prefix}_config_{timestamp}.json"
        self.config_dataset.save_to_file(config_file)
        
        # 保存模型
        model_file = f"{gai.MODEL_SAVE_DIR}/{prefix}_model_{timestamp}.pkl"
        self.agent.save_model(model_file)
        
        # 保存性能日志
        performance_file = f"{gai.DATA_SAVE_DIR}/{prefix}_performance_{timestamp}.json"
        with open(performance_file, 'w') as f:
            json.dump(self.performance_log, f, indent=2)
        
        # 保存迭代数据
        iteration_file = f"{gai.DATA_SAVE_DIR}/{prefix}_iterations_{timestamp}.json"
        with open(iteration_file, 'w') as f:
            json.dump(self.training_iterations, f, indent=2)
        
        # 保存强化训练摘要
        summary = {
            'total_iterations': total_iterations,
            'final_training_success': self.training_iterations[-1]['training_success'] if self.training_iterations else 0,
            'final_test_success': self.training_iterations[-1]['test_success'] if self.training_iterations else 0,
            'training_time': datetime.now().isoformat(),
            'files': {
                'training_file': training_file,
                'config_file': config_file,
                'model_file': model_file,
                'performance_file': performance_file,
                'iteration_file': iteration_file
            }
        }
        
        summary_file = f"{gai.DATA_SAVE_DIR}/{prefix}_summary_{timestamp}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n强化训练数据已保存:")
        print(f"  - 训练记录: {os.path.basename(training_file)}")
        print(f"  - 配置文件: {os.path.basename(config_file)}")
        print(f"  - 模型文件: {os.path.basename(model_file)}")
        print(f"  - 性能日志: {os.path.basename(performance_file)}")
        print(f"  - 迭代数据: {os.path.basename(iteration_file)}")
        print(f"  - 训练摘要: {os.path.basename(summary_file)}")
        
        return summary['files']
    
    def analyze_enhanced_training(self):
        """分析强化训练结果"""
        if not self.training_iterations:
            print("没有强化训练数据可分析")
            return
        
        print(f"\n{'='*50}")
        print("强化训练分析结果")
        print(f"{'='*50}")
        
        # 计算总体统计
        training_successes = [iter_result['training_success'] for iter_result in self.training_iterations]
        test_successes = [iter_result['test_success'] for iter_result in self.training_iterations]
        
        avg_training_success = sum(training_successes) / len(training_successes)
        avg_test_success = sum(test_successes) / len(test_successes)
        max_training_success = max(training_successes)
        max_test_success = max(test_successes)
        
        print(f"总迭代次数: {len(self.training_iterations)}")
        print(f"平均训练成功率: {avg_training_success:.3f}")
        print(f"平均测试成功率: {avg_test_success:.3f}")
        print(f"最高训练成功率: {max_training_success:.3f}")
        print(f"最高测试成功率: {max_test_success:.3f}")
        
        # 分析训练趋势
        if len(self.training_iterations) > 1:
            first_half = self.training_iterations[:len(self.training_iterations)//2]
            second_half = self.training_iterations[len(self.training_iterations)//2:]
            
            first_avg = sum(iter_result['test_success'] for iter_result in first_half) / len(first_half)
            second_avg = sum(iter_result['test_success'] for iter_result in second_half) / len(second_half)
            
            improvement = second_avg - first_avg
            print(f"训练改进: {improvement:+.3f}")
            
            if improvement > 0:
                print("✓ 训练效果在提升")
            else:
                print("✗ 训练效果未明显提升")
        
        # 显示每次迭代的详细结果
        print(f"\n详细迭代结果:")
        for iter_result in self.training_iterations:
            print(f"  迭代 {iter_result['iteration']}: "
                  f"训练={iter_result['training_success']:.3f}, "
                  f"测试={iter_result['test_success']:.3f}, "
                  f"学习率={iter_result['learning_rate']:.6f}")

def interactive_enhanced_training():
    """交互式强化训练"""
    print("=== 强化训练系统 ===")
    print("基于已有模型和数据集的迭代强化训练")
    
    # 创建强化训练器
    trainer = EnhancedTrainer()
    
    # 显示现有模型和数据
    print("\n扫描现有模型和数据...")
    model_file = trainer.find_latest_model()
    training_file = trainer.find_latest_training_data()
    
    if model_file:
        print(f"找到最新模型: {os.path.basename(model_file)}")
    else:
        print("未找到现有模型，将从头开始训练")
    
    if training_file:
        print(f"找到最新训练数据: {os.path.basename(training_file)}")
    else:
        print("未找到现有训练数据")
    
    # 获取训练参数
    print("\n设置训练参数:")
    
    try:
        iterations = int(input("迭代次数 (默认 5): ") or "5")
        episodes_per_iteration = int(input("每次迭代训练轮次 (默认 300): ") or "300")
        
        maze_size_input = input("迷宫大小 (3-5, 默认随机): ").strip()
        maze_size = int(maze_size_input) if maze_size_input else None
        
        hole_count_input = input("Hole数量 (1-5, 默认随机): ").strip()
        hole_count = int(hole_count_input) if hole_count_input else None
        
        use_random_goal = input("使用随机目标位置? (y/n, 默认 y): ").strip().lower() != 'n'
        
        goal_pos = None
        if not use_random_goal:
            goal_input = input("目标位置 (格式: x,y, 如 4,4): ").strip()
            if goal_input:
                try:
                    x, y = map(int, goal_input.split(','))
                    goal_pos = (x, y)
                except ValueError:
                    print("位置格式错误，使用随机目标")
                    use_random_goal = True
        
        verbose = input("显示详细训练进度? (y/n, 默认 y): ").strip().lower() != 'n'
        
    except ValueError as e:
        print(f"参数输入错误: {e}，使用默认值")
        iterations = 5
        episodes_per_iteration = 300
        maze_size = None
        hole_count = None
        use_random_goal = True
        verbose = True
    
    # 开始强化训练
    results, files = trainer.enhanced_training_cycle(
        iterations=iterations,
        episodes_per_iteration=episodes_per_iteration,
        maze_size=maze_size,
        hole_count=hole_count,
        goal_pos=goal_pos,
        use_random_goal=use_random_goal,
        verbose=verbose
    )
    
    return trainer, results, files

def batch_enhanced_training(configs):
    """批量强化训练 - 使用预定义配置"""
    all_results = {}
    
    for config_name, config in configs.items():
        print(f"\n{'='*60}")
        print(f"批量训练配置: {config_name}")
        print(f"{'='*60}")
        
        trainer = EnhancedTrainer()
        
        results, files = trainer.enhanced_training_cycle(
            iterations=config.get('iterations', 3),
            episodes_per_iteration=config.get('episodes_per_iteration', 200),
            maze_size=config.get('maze_size'),
            hole_count=config.get('hole_count'),
            goal_pos=config.get('goal_pos'),
            use_random_goal=config.get('use_random_goal', True),
            verbose=config.get('verbose', False)
        )
        
        all_results[config_name] = {
            'results': results,
            'files': files,
            'final_test_success': results[-1]['test_success'] if results else 0
        }
    
    # 比较批量训练结果
    print(f"\n{'='*60}")
    print("批量训练结果比较")
    print(f"{'='*60}")
    
    for config_name, result_info in all_results.items():
        final_success = result_info['final_test_success']
        print(f"{config_name}: 最终测试成功率 = {final_success:.3f}")
    
    best_config = max(all_results.items(), key=lambda x: x[1]['final_test_success'])
    print(f"\n最佳配置: {best_config[0]} (成功率: {best_config[1]['final_test_success']:.3f})")
    
    return all_results

if __name__ == "__main__":
    import random  # 确保random被导入
    
    # 确保目录存在
    for directory in [gai.MODEL_SAVE_DIR, gai.DATA_SAVE_DIR, gai.CONFIG_SAVE_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
    
    print("选择训练模式:")
    print("1. 交互式强化训练")
    print("2. 批量强化训练")
    print("3. 快速测试")
    
    choice = input("请输入选择 (1-3): ").strip()
    
    if choice == "1":
        # 交互式训练
        trainer, results, files = interactive_enhanced_training()
        
    elif choice == "2":
        # 批量训练配置
        batch_configs = {
            "小迷宫训练": {
                'iterations': 3,
                'episodes_per_iteration': 200,
                'maze_size': 3,
                'hole_count': 2,
                'verbose': False
            },
            "中等迷宫训练": {
                'iterations': 4,
                'episodes_per_iteration': 250,
                'maze_size': 4,
                'hole_count': 3,
                'verbose': False
            },
            "大迷宫训练": {
                'iterations': 5,
                'episodes_per_iteration': 300,
                'maze_size': 5,
                'hole_count': 4,
                'verbose': False
            }
        }
        
        all_results = batch_enhanced_training(batch_configs)
        
    elif choice == "3":
        # 快速测试
        print("快速测试模式...")
        trainer = EnhancedTrainer()
        if trainer.load_latest_assets():
            test_success = trainer.test_agent(test_episodes=10, verbose=True)
            print(f"当前模型测试成功率: {test_success:.2f}")
        else:
            print("未找到可测试的模型")
    
    else:
        print("无效选择，运行交互式训练")
        trainer, results, files = interactive_enhanced_training()
    
    print(f"\n{'='*50}")
    print("强化训练完成!")
    print(f"{'='*50}")
