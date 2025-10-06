"""
maze_rl_complete.py
完整的迷宫强化学习系统 - 整合了基础框架和优化训练器
"""

import random
import numpy as np
from collections import defaultdict
import time
import json
import os
from datetime import datetime
import pickle
import math

# ==================== 全局配置变量 ====================
# 迷宫配置
MAX_MAZE_SIZE = 5
MIN_MAZE_SIZE = 3
MAX_HOLES = 5
MIN_HOLES = 1

# 训练配置
DEFAULT_TRAINING_EPISODES = 100
MAX_TRAINING_EPISODES = 10000
LEARNING_RATE = 0.001
GAMMA = 0.99
HIDDEN_SIZE = 32
MEMORY_SIZE = 500
BATCH_SIZE = 16

# 数值稳定性配置
GRADIENT_CLIP = 1.0
WEIGHT_DECAY = 1e-4
EPSILON = 1e-8

# 文件配置
MODEL_SAVE_DIR = "maze_models"
DATA_SAVE_DIR = "training_data"
CONFIG_SAVE_DIR = "configs"

# ==================== 数值计算引擎 ====================

class NumericalEngine:
    """数值计算引擎 - 专门处理数值稳定性"""
    
    @staticmethod
    def safe_softmax(x):
        """数值稳定的softmax"""
        x = x - np.max(x)
        exp_x = np.exp(x)
        return exp_x / (np.sum(exp_x) + EPSILON)
    
    @staticmethod
    def safe_divide(a, b):
        """安全的除法"""
        return a / (b + EPSILON)
    
    @staticmethod
    def clip_gradients(grad, clip_value=GRADIENT_CLIP):
        """梯度裁剪"""
        norm = np.linalg.norm(grad)
        if norm > clip_value:
            grad = grad * clip_value / norm
        return grad
    
    @staticmethod
    def initialize_weights(input_dim, output_dim):
        """Xavier初始化"""
        scale = math.sqrt(2.0 / (input_dim + output_dim))
        return np.random.normal(0, scale, (input_dim, output_dim))
    
    @staticmethod
    def relu(x):
        """ReLU激活函数"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """ReLU导数"""
        return (x > 0).astype(float)
    
    @staticmethod
    def normalize_vector(v):
        """向量归一化"""
        norm = np.linalg.norm(v)
        if norm > 0:
            return v / norm
        return v

# ==================== 数据集接口 ====================

class MazeDataset:
    """迷宫数据集基类"""
    def __init__(self):
        self.data = []
    
    def load_from_file(self, filename):
        """从文件加载数据集"""
        try:
            with open(filename, 'r') as f:
                self.data = json.load(f)
            return True
        except Exception as e:
            print(f"加载数据集失败: {e}")
            return False
    
    def save_to_file(self, filename):
        """保存数据集到文件"""
        try:
            with open(filename, 'w') as f:
                json.dump(self.data, f, indent=2)
            return True
        except Exception as e:
            print(f"保存数据集失败: {e}")
            return False

class TrainingDataset(MazeDataset):
    """训练数据集 - 存储训练结果和经验"""
    def __init__(self):
        super().__init__()
        self.training_history = []
        self.model_weights = {}
        self.performance_metrics = {}
    
    def add_training_record(self, episode, success, total_reward, steps, maze_config):
        """添加训练记录"""
        record = {
            'episode': episode,
            'success': success,
            'total_reward': total_reward,
            'steps': steps,
            'timestamp': datetime.now().isoformat(),
            'maze_config': maze_config
        }
        self.training_history.append(record)
    
    def get_success_rate(self, window=100):
        """计算最近的成功率"""
        if len(self.training_history) < window:
            window = len(self.training_history)
        recent = self.training_history[-window:]
        successes = sum(1 for r in recent if r['success'])
        return successes / window if window > 0 else 0

class ConfigDataset(MazeDataset):
    """配置数据集 - 存储迷宫配置和训练参数"""
    def __init__(self):
        super().__init__()
        self.training_configs = []
        self.maze_configs = []
    
    def add_training_config(self, episodes, learning_rate, gamma, hidden_size):
        """添加训练配置"""
        config = {
            'episodes': episodes,
            'learning_rate': learning_rate,
            'gamma': gamma,
            'hidden_size': hidden_size,
            'created': datetime.now().isoformat()
        }
        self.training_configs.append(config)
    
    def add_maze_config(self, size, goal_pos, holes, start_pos=None):
        """添加迷宫配置"""
        config = {
            'size': size,
            'goal_pos': goal_pos,
            'holes': holes,
            'start_pos': start_pos,
            'created': datetime.now().isoformat()
        }
        self.maze_configs.append(config)

# ==================== 核心库组件 ====================

class MazeEnvironment:
    def __init__(self, size=None, goal_pos=None, holes=None, start_pos=None):
        self.size = size or random.randint(MIN_MAZE_SIZE, MAX_MAZE_SIZE)
        self.goal_pos = goal_pos
        self.holes = holes or []
        self.start_pos = start_pos
        self.reset()
    
    def reset(self):
        # 如果未提供起始位置，随机生成
        if self.start_pos is None:
            self.agent_pos = (random.randint(0, self.size-1), random.randint(0, self.size-1))
        else:
            self.agent_pos = self.start_pos
        
        # 如果未提供终点，随机生成（确保不与起点相同）
        if self.goal_pos is None:
            self.goal_pos = self.agent_pos
            while self.goal_pos == self.agent_pos:
                self.goal_pos = (random.randint(0, self.size-1), random.randint(0, self.size-1))
        
        # 如果未提供holes，随机生成
        if not self.holes:
            num_holes = random.randint(MIN_HOLES, MAX_HOLES)
            self.holes = []
            for _ in range(num_holes):
                hole = self.agent_pos
                while hole == self.agent_pos or hole == self.goal_pos or hole in self.holes:
                    hole = (random.randint(0, self.size-1), random.randint(0, self.size-1))
                self.holes.append(hole)
        
        self.steps = 0
        self.max_steps = self.size * self.size * 2
        self.initial_config = {
            'size': self.size,
            'start_pos': self.agent_pos,
            'goal_pos': self.goal_pos,
            'holes': self.holes.copy()
        }
        
        return self.get_state()
    
    def get_state(self):
        return self.agent_pos
    
    def step(self, action):
        x, y = self.agent_pos
        
        # 动作: 0-上, 1-右, 2-下, 3-左
        if action == 0 and x > 0:  # 上
            x -= 1
        elif action == 1 and y < self.size-1:  # 右
            y += 1
        elif action == 2 and x < self.size-1:  # 下
            x += 1
        elif action == 3 and y > 0:  # 左
            y -= 1
        
        new_pos = (x, y)
        self.agent_pos = new_pos
        self.steps += 1
        
        # 检查是否到达终点
        if new_pos == self.goal_pos:
            return self.get_state(), 10, True, "成功到达终点!"
        
        # 检查是否掉入hole
        if new_pos in self.holes:
            return self.get_state(), -10, True, "掉入陷阱!"
        
        # 检查步数限制
        if self.steps >= self.max_steps:
            return self.get_state(), -1, True, "步数用尽!"
        
        # 正常移动的小惩罚
        return self.get_state(), -0.1, False, "继续探索"
    
    def get_config(self):
        """返回当前迷宫配置"""
        return self.initial_config

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.engine = NumericalEngine()
        self.weights1 = self.engine.initialize_weights(input_size, hidden_size)
        self.weights2 = self.engine.initialize_weights(hidden_size, output_size)
        self.bias1 = np.zeros(hidden_size)
        self.bias2 = np.zeros(output_size)
        
        # 用于反向传播的缓存
        self.last_input = None
        self.last_hidden = None
    
    def forward(self, x):
        """前向传播"""
        self.last_input = x.copy()
        
        # 隐藏层
        hidden_input = np.dot(x, self.weights1) + self.bias1
        self.last_hidden = self.engine.relu(hidden_input)
        
        # 输出层
        output = np.dot(self.last_hidden, self.weights2) + self.bias2
        return output
    
    def get_action_probabilities(self, x):
        """获取动作概率"""
        logits = self.forward(x)
        return self.engine.safe_softmax(logits)
    
    def backward(self, error, learning_rate):
        """反向传播"""
        # 输出层梯度
        d_weights2 = np.outer(self.last_hidden, error)
        d_bias2 = error.copy()
        
        # 隐藏层梯度
        hidden_error = np.dot(self.weights2, error)
        hidden_error *= self.engine.relu_derivative(self.last_hidden)
        
        d_weights1 = np.outer(self.last_input, hidden_error)
        d_bias1 = hidden_error.copy()
        
        # 梯度裁剪
        d_weights1 = self.engine.clip_gradients(d_weights1)
        d_weights2 = self.engine.clip_gradients(d_weights2)
        d_bias1 = self.engine.clip_gradients(d_bias1)
        d_bias2 = self.engine.clip_gradients(d_bias2)
        
        # 更新权重（带权重衰减）
        self.weights1 += learning_rate * (d_weights1 - WEIGHT_DECAY * self.weights1)
        self.weights2 += learning_rate * (d_weights2 - WEIGHT_DECAY * self.weights2)
        self.bias1 += learning_rate * d_bias1
        self.bias2 += learning_rate * d_bias2
    
    def get_weights(self):
        """获取所有权重和偏置"""
        return {
            'weights1': self.weights1.tolist(),
            'weights2': self.weights2.tolist(),
            'bias1': self.bias1.tolist(),
            'bias2': self.bias2.tolist()
        }
    
    def set_weights(self, weights_dict):
        """设置权重和偏置"""
        self.weights1 = np.array(weights_dict['weights1'])
        self.weights2 = np.array(weights_dict['weights2'])
        self.bias1 = np.array(weights_dict['bias1'])
        self.bias2 = np.array(weights_dict['bias2'])

class ReinforcementLearningAgent:
    def __init__(self, state_size=2, action_size=4, hidden_size=HIDDEN_SIZE, 
                 learning_rate=LEARNING_RATE, gamma=GAMMA):
        self.state_size = state_size
        self.action_size = action_size
        self.hidden_size = hidden_size
        
        self.policy_net = NeuralNetwork(state_size, hidden_size, action_size)
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.998
        
        self.memory = []
        self.memory_size = MEMORY_SIZE
        self.batch_size = BATCH_SIZE
        
        self.hole_penalties = defaultdict(float)
        self.penalty_decay = 0.95
        
        self.training_history = []
        self.engine = NumericalEngine()
    
    def get_state_representation(self, state):
        """状态表示"""
        x, y = state
        state_vec = np.zeros(self.state_size)
        state_vec[0] = x / (MAX_MAZE_SIZE - 1)
        state_vec[1] = y / (MAX_MAZE_SIZE - 1)
        return state_vec
    
    def choose_action(self, state):
        """选择动作（确保数值稳定性）"""
        state_vec = self.get_state_representation(state)
        
        # ε-贪婪策略
        if random.random() <= self.epsilon:
            return random.randint(0, self.action_size - 1)
        
        try:
            action_probs = self.policy_net.get_action_probabilities(state_vec)
            
            # 应用hole惩罚
            x, y = state
            for action in range(self.action_size):
                new_x, new_y = x, y
                if action == 0 and x > 0:
                    new_x -= 1
                elif action == 1 and y < MAX_MAZE_SIZE-1:
                    new_y += 1
                elif action == 2 and x < MAX_MAZE_SIZE-1:
                    new_x += 1
                elif action == 3 and y > 0:
                    new_y -= 1
                
                penalty = self.hole_penalties.get((new_x, new_y), 0)
                action_probs[action] = max(0, action_probs[action] * (1.0 - penalty))
            
            # 确保概率有效
            action_probs = np.nan_to_num(action_probs, nan=1.0/self.action_size)
            action_probs = np.clip(action_probs, 0, 1)
            
            # 重新归一化
            prob_sum = np.sum(action_probs)
            if prob_sum <= 0:
                action_probs = np.ones(self.action_size) / self.action_size
            else:
                action_probs = action_probs / prob_sum
            
            return np.random.choice(self.action_size, p=action_probs)
            
        except (ValueError, RuntimeError):
            # 如果出现数值问题，回退到随机选择
            return random.randint(0, self.action_size - 1)
    
    def remember(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        
        # 记录hole惩罚
        if reward == -10:
            self.hole_penalties[state] = min(self.hole_penalties[state] + 0.05, 0.3)
    
    def decay_penalties(self):
        """衰减hole惩罚"""
        for pos in list(self.hole_penalties.keys()):
            self.hole_penalties[pos] *= self.penalty_decay
            if self.hole_penalties[pos] < 0.01:
                del self.hole_penalties[pos]
    
    def replay(self):
        """经验回放"""
        if len(self.memory) < self.batch_size:
            return
        
        # 随机采样批次
        batch = random.sample(self.memory, min(self.batch_size, len(self.memory)))
        
        for state, action, reward, next_state, done in batch:
            state_vec = self.get_state_representation(state)
            next_state_vec = self.get_state_representation(next_state)
            
            # 计算目标Q值
            target = reward
            if not done:
                next_q_values = self.policy_net.forward(next_state_vec)
                target += self.gamma * np.max(next_q_values)
            
            # 计算当前Q值
            current_q_values = self.policy_net.forward(state_vec)
            
            # 计算误差
            error = np.zeros(self.action_size)
            error[action] = target - current_q_values[action]
            
            # 反向传播
            self.policy_net.backward(error, self.learning_rate)
        
        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 衰减hole惩罚
        self.decay_penalties()
    
    def save_model(self, filename):
        """保存模型"""
        model_data = {
            'weights': self.policy_net.get_weights(),
            'agent_params': {
                'state_size': self.state_size,
                'action_size': self.action_size,
                'hidden_size': self.hidden_size,
                'learning_rate': self.learning_rate,
                'gamma': self.gamma,
                'epsilon': self.epsilon
            },
            'hole_penalties': dict(self.hole_penalties)
        }
        
        try:
            with open(filename, 'wb') as f:
                pickle.dump(model_data, f)
            return True
        except Exception as e:
            print(f"保存模型失败: {e}")
            return False
    
    def load_model(self, filename):
        """加载模型"""
        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.policy_net.set_weights(model_data['weights'])
            params = model_data.get('agent_params', {})
            self.hole_penalties = defaultdict(float, model_data.get('hole_penalties', {}))
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False

# ==================== 基础训练管理器 ====================

class MazeTrainer:
    def __init__(self):
        self.agent = None
        self.environment = None
        self.training_dataset = TrainingDataset()
        self.config_dataset = ConfigDataset()
        self.ensure_directories()
    
    def ensure_directories(self):
        """确保保存目录存在"""
        for directory in [MODEL_SAVE_DIR, DATA_SAVE_DIR, CONFIG_SAVE_DIR]:
            if not os.path.exists(directory):
                os.makedirs(directory)
    
    def initialize_agent(self, **kwargs):
        """初始化智能体"""
        self.agent = ReinforcementLearningAgent(**kwargs)
        return self.agent
    
    def initialize_environment(self, **kwargs):
        """初始化环境"""
        self.environment = MazeEnvironment(**kwargs)
        return self.environment
    
    def train(self, episodes=DEFAULT_TRAINING_EPISODES, verbose=True):
        """训练智能体"""
        if self.agent is None:
            self.initialize_agent()
        if self.environment is None:
            self.initialize_environment()
        
        success_count = 0
        recent_successes = 0
        
        start_time = time.time()
        
        for episode in range(episodes):
            try:
                state = self.environment.reset()
                total_reward = 0
                done = False
                
                while not done:
                    action = self.agent.choose_action(state)
                    next_state, reward, done, info = self.environment.step(action)
                    
                    self.agent.remember(state, action, reward, next_state, done)
                    state = next_state
                    total_reward += reward
                
                # 经验回放
                self.agent.replay()
                
                # 记录结果
                success = (reward == 10)
                if success:
                    success_count += 1
                    recent_successes += 1
                
                # 输出进度
                if verbose and (episode + 1) % 50 == 0:
                    success_rate = recent_successes / 50
                    print(f"轮次 {episode + 1}: 成功率 {success_rate:.2f}, 探索率 {self.agent.epsilon:.3f}")
                    recent_successes = 0
                    
            except Exception as e:
                if verbose:
                    print(f"轮次 {episode + 1} 发生错误: {e}")
                continue
        
        training_time = time.time() - start_time
        overall_success_rate = success_count / episodes
        
        if verbose:
            print(f"\n训练完成!")
            print(f"总轮次: {episodes}, 成功率: {overall_success_rate:.2f}")
            print(f"训练时间: {training_time:.2f}秒")
        
        return overall_success_rate
    
    def test_agent(self, test_episodes=10, verbose=True):
        """测试智能体"""
        if self.agent is None:
            print("错误: 未初始化智能体")
            return 0
        
        if self.environment is None:
            self.initialize_environment()
        
        successes = 0
        
        for episode in range(test_episodes):
            state = self.environment.reset()
            done = False
            
            while not done:
                action = self.agent.choose_action(state)
                next_state, reward, done, info = self.environment.step(action)
                state = next_state
            
            if reward == 10:
                successes += 1
            
            if verbose:
                print(f"测试 {episode + 1}: {info}")
        
        success_rate = successes / test_episodes
        
        if verbose:
            print(f"测试成功率: {success_rate:.2f}")
        
        return success_rate
    
    def save_training_data(self, prefix="maze_training"):
        """保存训练数据"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存训练数据集
        training_file = f"{DATA_SAVE_DIR}/{prefix}_{timestamp}.json"
        self.training_dataset.save_to_file(training_file)
        
        # 保存配置数据集
        config_file = f"{CONFIG_SAVE_DIR}/{prefix}_config_{timestamp}.json"
        self.config_dataset.save_to_file(config_file)
        
        # 保存模型
        model_file = f"{MODEL_SAVE_DIR}/{prefix}_model_{timestamp}.pkl"
        self.agent.save_model(model_file)
        
        print(f"训练数据已保存:")
        print(f"  - 训练记录: {training_file}")
        print(f"  - 配置文件: {config_file}")
        print(f"  - 模型文件: {model_file}")
        
        return {
            'training_file': training_file,
            'config_file': config_file,
            'model_file': model_file
        }

# ==================== 优化训练管理器 ====================

class OptimizedMazeTrainer(MazeTrainer):
    """优化的迷宫训练器"""
    
    def __init__(self):
        super().__init__()
        self.performance_log = []
        self.best_success_rate = 0
        self.best_model_weights = None
    
    def adaptive_learning_rate(self, episode, total_episodes, base_lr=LEARNING_RATE):
        """自适应学习率调整"""
        progress = episode / total_episodes
        if progress < 0.3:
            return base_lr
        elif progress < 0.7:
            return base_lr * 0.5
        else:
            return base_lr * 0.1
    
    def dynamic_exploration(self, episode, total_episodes, base_epsilon=1.0):
        """动态探索策略"""
        progress = episode / total_episodes
        
        if progress < 0.2:
            min_epsilon = 0.3
            decay = 0.98
        elif progress < 0.6:
            min_epsilon = 0.15
            decay = 0.99
        else:
            min_epsilon = 0.05
            decay = 0.998
        
        epsilon = max(min_epsilon, base_epsilon * (decay ** episode))
        return epsilon, min_epsilon, decay
    
    def curriculum_learning(self, episode, total_episodes):
        """课程学习：从简单到复杂的训练过程"""
        progress = episode / total_episodes
        
        if progress < 0.3:
            size = 3
            max_holes = 2
        elif progress < 0.7:
            size = 4
            max_holes = 3
        else:
            size = MAX_MAZE_SIZE
            max_holes = MAX_HOLES
        
        return size, max_holes
    
    def prioritized_experience_replay(self, batch_size=16):
        """优先经验回放（简化版）"""
        if len(self.agent.memory) < batch_size:
            return random.sample(self.agent.memory, len(self.agent.memory))
        
        successful = [exp for exp in self.agent.memory if exp[2] == 10]
        failures = [exp for exp in self.agent.memory if exp[2] == -10]
        others = [exp for exp in self.agent.memory if exp[2] not in [10, -10]]
        
        batch = []
        if successful:
            batch.extend(random.sample(successful, min(len(successful), batch_size // 3)))
        if failures:
            batch.extend(random.sample(failures, min(len(failures), batch_size // 3)))
        
        remaining = batch_size - len(batch)
        if others and remaining > 0:
            batch.extend(random.sample(others, min(len(others), remaining)))
        
        if len(batch) < batch_size:
            additional = random.sample(self.agent.memory, batch_size - len(batch))
            batch.extend(additional)
        
        return batch
    
    def enhanced_reward_system(self, state, action, reward, next_state, done, steps):
        """增强的奖励系统"""
        enhanced_reward = reward
        
        if reward == 10:
            step_bonus = max(0, (self.environment.max_steps - steps) / self.environment.max_steps * 3)
            enhanced_reward += step_bonus
        
        elif reward == -10:
            current_x, current_y = state
            goal_x, goal_y = self.environment.goal_pos
            distance = abs(current_x - goal_x) + abs(current_y - goal_y)
            distance_penalty = -distance * 0.3
            enhanced_reward += distance_penalty
        
        else:
            current_x, current_y = state
            next_x, next_y = next_state
            goal_x, goal_y = self.environment.goal_pos
            
            current_dist = abs(current_x - goal_x) + abs(current_y - goal_y)
            next_dist = abs(next_x - goal_x) + abs(next_y - goal_y)
            
            if next_dist < current_dist:
                enhanced_reward += 0.05
            elif next_dist > current_dist:
                enhanced_reward -= 0.02
        
        return enhanced_reward
    
    def train_with_optimizations(self, episodes=500, verbose=True, save_checkpoints=True):
        """使用优化策略进行训练"""
        if self.agent is None:
            self.initialize_agent()
        
        success_count = 0
        recent_successes = 0
        start_time = time.time()
        
        print("开始优化训练...")
        print("优化策略: 自适应学习率, 动态探索, 课程学习, 优先经验回放")
        
        for episode in range(episodes):
            try:
                size, max_holes = self.curriculum_learning(episode, episodes)
                
                if episode == 0 or episode % 50 == 0:
                    self.initialize_environment(
                        size=size,
                        goal_pos=None,
                        holes=None,
                        start_pos=None
                    )
                
                state = self.environment.reset()
                total_reward = 0
                done = False
                step_count = 0
                
                self.agent.epsilon, self.agent.epsilon_min, self.agent.epsilon_decay = \
                    self.dynamic_exploration(episode, episodes)
                
                while not done:
                    action = self.agent.choose_action(state)
                    next_state, reward, done, info = self.environment.step(action)
                    
                    enhanced_reward = self.enhanced_reward_system(
                        state, action, reward, next_state, done, step_count
                    )
                    
                    self.agent.remember(state, action, enhanced_reward, next_state, done)
                    state = next_state
                    total_reward += enhanced_reward
                    step_count += 1
                
                if len(self.agent.memory) >= self.agent.batch_size:
                    batch = self.prioritized_experience_replay(self.agent.batch_size)
                    original_memory = self.agent.memory.copy()
                    self.agent.memory = batch
                    self.agent.replay()
                    self.agent.memory = original_memory
                
                success = (reward == 10)
                if success:
                    success_count += 1
                    recent_successes += 1
                
                self.performance_log.append({
                    'episode': episode,
                    'success': success,
                    'total_reward': total_reward,
                    'steps': step_count,
                    'epsilon': self.agent.epsilon,
                    'maze_size': self.environment.size,
                    'holes_count': len(self.environment.holes)
                })
                
                current_success_rate = recent_successes / min(50, episode + 1)
                if current_success_rate > self.best_success_rate and episode > 50:
                    self.best_success_rate = current_success_rate
                    self.best_model_weights = self.agent.policy_net.get_weights()
                
                if verbose and (episode + 1) % 50 == 0:
                    success_rate = recent_successes / 50
                    avg_reward = np.mean([log['total_reward'] for log in self.performance_log[-50:]])
                    print(f"轮次 {episode + 1}: 成功率 {success_rate:.2f}, 平均奖励 {avg_reward:.2f}, "
                          f"探索率 {self.agent.epsilon:.3f}, 迷宫大小 {self.environment.size}")
                    recent_successes = 0
                
                if save_checkpoints and (episode + 1) % 200 == 0:
                    self.save_checkpoint(episode + 1)
                    
            except Exception as e:
                if verbose:
                    print(f"轮次 {episode + 1} 发生错误: {e}")
                continue
        
        training_time = time.time() - start_time
        overall_success_rate = success_count / episodes
        
        if self.best_model_weights:
            self.agent.policy_net.set_weights(self.best_model_weights)
            print(f"恢复最佳模型 (成功率: {self.best_success_rate:.2f})")
        
        if verbose:
            print(f"\n优化训练完成!")
            print(f"总轮次: {episodes}, 最终成功率: {overall_success_rate:.2f}")
            print(f"最佳成功率: {self.best_success_rate:.2f}")
            print(f"训练时间: {training_time:.2f}秒")
        
        return overall_success_rate
    
    def save_checkpoint(self, episode, prefix="optimized_checkpoint"):
        """保存训练检查点"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_file = f"{MODEL_SAVE_DIR}/{prefix}_ep{episode}_{timestamp}.pkl"
        self.agent.save_model(model_file)
        
        log_file = f"{DATA_SAVE_DIR}/{prefix}_log_{timestamp}.json"
        with open(log_file, 'w') as f:
            json.dump(self.performance_log, f, indent=2)
        
        print(f"检查点已保存: 轮次 {episode}, 模型: {model_file}")
    
    def save_training_data(self, prefix="optimized_training"):
        """保存训练数据 - 优化版本"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存训练数据集
        training_file = f"{DATA_SAVE_DIR}/{prefix}_{timestamp}.json"
        self.training_dataset.save_to_file(training_file)
        
        # 保存配置数据集
        config_file = f"{CONFIG_SAVE_DIR}/{prefix}_config_{timestamp}.json"
        self.config_dataset.save_to_file(config_file)
        
        # 保存模型
        model_file = f"{MODEL_SAVE_DIR}/{prefix}_model_{timestamp}.pkl"
        self.agent.save_model(model_file)
        
        # 保存性能日志
        performance_file = f"{DATA_SAVE_DIR}/{prefix}_performance_{timestamp}.json"
        with open(performance_file, 'w') as f:
            json.dump(self.performance_log, f, indent=2)
        
        print(f"优化训练数据已保存:")
        print(f"  - 训练记录: {training_file}")
        print(f"  - 配置文件: {config_file}")
        print(f"  - 模型文件: {model_file}")
        print(f"  - 性能日志: {performance_file}")
        
        return {
            'training_file': training_file,
            'config_file': config_file,
            'model_file': model_file,
            'performance_file': performance_file
        }
    
    def load_optimized_model(self, model_file, performance_file=None):
        """加载优化模型和性能数据"""
        if self.agent is None:
            self.initialize_agent()
        
        # 加载模型
        if os.path.exists(model_file):
            self.agent.load_model(model_file)
            print(f"模型已加载: {model_file}")
        
        # 加载性能数据
        if performance_file and os.path.exists(performance_file):
            with open(performance_file, 'r') as f:
                self.performance_log = json.load(f)
            print(f"性能数据已加载: {performance_file}")
    
    def analyze_performance(self):
        """分析训练性能"""
        if not self.performance_log:
            print("没有可分析的性能数据")
            return
        
        successes = [log for log in self.performance_log if log['success']]
        failures = [log for log in self.performance_log if not log['success']]
        
        total_episodes = len(self.performance_log)
        success_rate = len(successes) / total_episodes
        
        avg_steps_success = np.mean([log['steps'] for log in successes]) if successes else 0
        avg_steps_failure = np.mean([log['steps'] for log in failures]) if failures else 0
        
        avg_reward_success = np.mean([log['total_reward'] for log in successes]) if successes else 0
        avg_reward_failure = np.mean([log['total_reward'] for log in failures]) if failures else 0
        
        print("\n=== 性能分析 ===")
        print(f"总训练轮次: {total_episodes}")
        print(f"总体成功率: {success_rate:.2f}")
        print(f"成功回合平均步数: {avg_steps_success:.1f}")
        print(f"失败回合平均步数: {avg_steps_failure:.1f}")
        print(f"成功回合平均奖励: {avg_reward_success:.2f}")
        print(f"失败回合平均奖励: {avg_reward_failure:.2f}")
        
        maze_sizes = set(log['maze_size'] for log in self.performance_log)
        for size in sorted(maze_sizes):
            size_logs = [log for log in self.performance_log if log['maze_size'] == size]
            size_successes = [log for log in size_logs if log['success']]
            size_success_rate = len(size_successes) / len(size_logs) if size_logs else 0
            print(f"  迷宫大小 {size}x{size}: 成功率 {size_success_rate:.2f}")
        
        # 分析训练趋势
        if len(self.performance_log) >= 100:
            recent_100 = self.performance_log[-100:]
            recent_success_rate = sum(1 for log in recent_100 if log['success']) / 100
            print(f"最近100轮成功率: {recent_success_rate:.2f}")

# ==================== 高级训练管理器 ====================

class AdvancedMazeTrainer(OptimizedMazeTrainer):
    """高级迷宫训练器 - 进一步优化"""
    
    def __init__(self):
        super().__init__()
        self.training_phases = []
    
    def multi_phase_training(self, phases=None):
        """多阶段训练 - 修复版本"""
        if phases is None:
            phases = [
                {'episodes': 200, 'maze_size': 3, 'max_holes': 2, 'learning_rate': 0.001},
                {'episodes': 300, 'maze_size': 4, 'max_holes': 3, 'learning_rate': 0.0005},
                {'episodes': 400, 'maze_size': 5, 'max_holes': 5, 'learning_rate': 0.0002}
            ]
        
        # 确保智能体已初始化
        if self.agent is None:
            self.initialize_agent()
        
        total_success_rate = 0
        total_episodes = 0
        
        for i, phase in enumerate(phases):
            print(f"\n=== 训练阶段 {i+1}/{len(phases)} ===")
            print(f"配置: {phase}")
            
            # 设置阶段特定的参数
            self.agent.learning_rate = phase['learning_rate']
            
            # 使用阶段特定的迷宫配置初始化环境
            self.initialize_environment(
                size=phase['maze_size'],
                goal_pos=None,
                holes=None,
                start_pos=None
            )
            
            # 训练当前阶段
            phase_success = self.train_with_optimizations(
                episodes=phase['episodes'],
                verbose=True,
                save_checkpoints=False
            )
            
            total_success_rate += phase_success * phase['episodes']
            total_episodes += phase['episodes']
            
            # 保存阶段结果
            self.training_phases.append({
                'phase': i+1,
                'config': phase,
                'success_rate': phase_success
            })
        
        overall_success_rate = total_success_rate / total_episodes
        print(f"\n多阶段训练完成! 总体成功率: {overall_success_rate:.2f}")
        
        return overall_success_rate
    
    def transfer_learning(self, base_model_file, fine_tune_episodes=300):
        """迁移学习 - 基于预训练模型进行微调"""
        print(f"使用迁移学习，基础模型: {base_model_file}")
        
        # 确保智能体已初始化
        if self.agent is None:
            self.initialize_agent()
        
        # 加载预训练模型
        if os.path.exists(base_model_file):
            self.agent.load_model(base_model_file)
            print("基础模型已加载")
        
        # 微调训练
        success_rate = self.train_with_optimizations(
            episodes=fine_tune_episodes,
            verbose=True
        )
        
        return success_rate
    
    def analyze_training_phases(self):
        """分析多阶段训练结果"""
        if not self.training_phases:
            print("没有多阶段训练数据可分析")
            return
        
        print("\n=== 多阶段训练分析 ===")
        for phase in self.training_phases:
            print(f"阶段 {phase['phase']}:")
            print(f"  配置: {phase['config']}")
            print(f"  成功率: {phase['success_rate']:.2f}")

# ==================== 演示和测试函数 ====================

def demo_basic_training():
    """演示基础训练"""
    print("=== 基础迷宫强化学习训练演示 ===")
    
    # 创建基础训练器
    trainer = MazeTrainer()
    
    # 使用基础配置训练
    print("\n1. 开始基础训练...")
    trainer.initialize_agent()
    trainer.initialize_environment()
    success_rate = trainer.train(episodes=200, verbose=True)
    
    # 测试基础训练后的智能体
    print("\n2. 测试基础训练后的智能体...")
    test_success = trainer.test_agent(test_episodes=10, verbose=True)
    
    print(f"\n基础训练完成! 训练成功率: {success_rate:.2f}, 测试成功率: {test_success:.2f}")
    
    return trainer, success_rate, test_success

def demo_optimized_training():
    """演示优化训练"""
    print("=== 优化迷宫强化学习训练演示 ===")
    
    # 创建优化训练器
    trainer = OptimizedMazeTrainer()
    
    # 使用优化策略训练
    print("\n1. 开始优化训练...")
    success_rate = trainer.train_with_optimizations(episodes=500, verbose=True)
    
    # 测试优化后的智能体
    print("\n2. 测试优化后的智能体...")
    test_success = trainer.test_agent(test_episodes=20, verbose=True)
    
    # 性能分析
    print("\n3. 训练性能分析...")
    trainer.analyze_performance()
    
    # 保存最终模型
    print("\n4. 保存优化模型...")
    saved_files = trainer.save_training_data("optimized_training")
    
    print(f"\n优化训练完成!")
    print(f"训练成功率: {success_rate:.2f}, 测试成功率: {test_success:.2f}")
    
    return trainer, success_rate, test_success

def demo_advanced_training():
    """演示高级训练"""
    print("\n" + "="*50)
    print("=== 高级迷宫强化学习训练演示 ===")
    
    # 创建高级训练器
    trainer = AdvancedMazeTrainer()
    
    # 使用多阶段训练
    print("\n1. 开始多阶段训练...")
    success_rate = trainer.multi_phase_training()
    
    # 测试高级训练后的智能体
    print("\n2. 测试高级训练后的智能体...")
    test_success = trainer.test_agent(test_episodes=20, verbose=True)
    
    # 性能分析
    print("\n3. 高级训练性能分析...")
    trainer.analyze_performance()
    trainer.analyze_training_phases()
    
    # 保存最终模型
    print("\n4. 保存高级模型...")
    saved_files = trainer.save_training_data("advanced_training")
    
    print(f"\n高级训练完成!")
    print(f"训练成功率: {success_rate:.2f}, 测试成功率: {test_success:.2f}")
    
    return trainer, success_rate, test_success

def compare_training_methods():
    """比较不同训练方法"""
    print("\n" + "="*50)
    print("=== 训练方法比较 ===")
    
    methods = [
        ("基础训练", MazeTrainer),
        ("优化训练", OptimizedMazeTrainer),
        ("高级训练", AdvancedMazeTrainer)
    ]
    
    results = {}
    
    for method_name, trainer_class in methods:
        print(f"\n--- {method_name} ---")
        trainer = trainer_class()
        
        if method_name == "基础训练":
            success_rate = trainer.train(episodes=200, verbose=False)
        elif method_name == "优化训练":
            success_rate = trainer.train_with_optimizations(episodes=200, verbose=False)
        else:  # 高级训练
            success_rate = trainer.multi_phase_training()
        
        test_success = trainer.test_agent(test_episodes=10, verbose=False)
        
        results[method_name] = {
            'training_success': success_rate,
            'test_success': test_success
        }
        
        print(f"训练成功率: {success_rate:.2f}")
        print(f"测试成功率: {test_success:.2f}")
    
    print("\n=== 方法比较结果 ===")
    for method, result in results.items():
        print(f"{method}: 训练={result['training_success']:.2f}, 测试={result['test_success']:.2f}")
    
    return results

def main():
    """主函数 - 选择性运行训练演示"""
    print("=== 迷宫强化学习完整系统 ===")
    print("选择要运行的演示:")
    print("1. 基础训练演示")
    print("2. 优化训练演示")
    print("3. 高级训练演示")
    print("4. 方法比较")
    print("5. 全部运行")
    
    choice = input("请输入选择 (1-5): ").strip()
    
    results = {}
    
    if choice == "1":
        trainer, train_success, test_success = demo_basic_training()
        results["基础训练"] = {'training_success': train_success, 'test_success': test_success}
    elif choice == "2":
        trainer, train_success, test_success = demo_optimized_training()
        results["优化训练"] = {'training_success': train_success, 'test_success': test_success}
    elif choice == "3":
        trainer, train_success, test_success = demo_advanced_training()
        results["高级训练"] = {'training_success': train_success, 'test_success': test_success}
    elif choice == "4":
        results = compare_training_methods()
    elif choice == "5":
        demo_basic_training()
        demo_optimized_training()
        demo_advanced_training()
        results = compare_training_methods()
    else:
        print("无效选择，运行优化训练演示")
        trainer, train_success, test_success = demo_optimized_training()
        results["优化训练"] = {'training_success': train_success, 'test_success': test_success}
    
    if results:
        print("\n=== 最终结果总结 ===")
        for method, result in results.items():
            print(f"{method}: 训练成功率={result['training_success']:.2f}, 测试成功率={result['test_success']:.2f}")
    
    print("\n=== 训练完成 ===")
    print("所有训练已完成! 您可以使用保存的模型进行进一步测试或部署。")

if __name__ == "__main__":
    main()
