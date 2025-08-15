import random
import numpy as np
from perlin_noise import PerlinNoise
import copy
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D

class Environment:
    def __init__(self, custom_start_points=None, custom_target_points=None):
        self.grid = self._generate_terrain()
        
        if custom_start_points is not None and custom_target_points is not None:
            global NUM_DRONES
            if len(custom_start_points) != len(custom_target_points):
                raise ValueError("El número de puntos de inicio y de destino debe coincidir.")
            if len(custom_start_points) != NUM_DRONES:
                 
                 NUM_DRONES = len(custom_start_points)
            
            self.start_points = self._validate_points(custom_start_points, "inicio")
            self.target_points = self._validate_points(custom_target_points, "destino")
        else:
            self.start_points = self._generate_points_auto(NUM_DRONES, side='left')
            self.target_points = self._generate_points_auto(NUM_DRONES, side='right')

    def _generate_terrain(self):
        noise_gen = PerlinNoise(octaves=4, seed=random.randint(1, 1000))
        grid = np.zeros((GRID_SIZE_X, GRID_SIZE_Y), dtype=int)
        for x in range(GRID_SIZE_X):
            for y in range(GRID_SIZE_Y):
                n = noise_gen([x * NOISE_SCALE, y * NOISE_SCALE])
                grid[x, y] = int((n + 0.5) * GRID_MAX_HEIGHT)
        return grid

    def _generate_points_auto(self, num_points, side='right'):
        points, y_step = [], GRID_SIZE_Y // (num_points + 1)
        for i in range(num_points):
            y = y_step * (i + 1)
            x = 0 if side == 'left' else GRID_SIZE_X - 1
            z = self.grid[x, y]
            points.append((x, y, z))
        return points

    def _validate_points(self, points_list, point_type):
        validated_points = []
        for i, (x, y, z) in enumerate(points_list):
            if not (0 <= x < GRID_SIZE_X and 0 <= y < GRID_SIZE_Y):
                raise ValueError(f"El punto de {point_type} {i} ({x},{y}) está fuera de los límites de la cuadrícula ({GRID_SIZE_X}x{GRID_SIZE_Y}).")
            
            if z < self.grid[x, y]:
                
                validated_points.append((x, y, self.grid[x, y]))
            else:
                validated_points.append((x, y, z))
        return validated_points

    def get_cost(self, pos1, pos2, consumption_rate):
        x1, y1, z1 = pos1; x2, y2, z2 = pos2
        base_cost = np.sqrt((x1-x2)**2 + (y1-y2)**2) * consumption_rate
        height_diff = z2 - z1
        base_cost += height_diff * HEIGHT_COST_MULTIPLIER * consumption_rate
        return base_cost

    def get_valid_neighbors(self, pos):
        x, y, _ = pos; neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0: continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < GRID_SIZE_X and 0 <= ny < GRID_SIZE_Y:
                    nz = self.grid[nx, ny]
                    neighbors.append((nx, ny, nz))
        return neighbors

class BaseOptimizer:
    def __init__(self, environment):
        self.env = environment
        self.total_fitness_calls = 0
        self.fitness_history = []
        self.best_solution = None
        self.best_fitness = float('inf')
        self.iterations_run = 0
        self.best_fitness_breakdown = {}

    def calculate_fitness(self, solution):
        self.total_fitness_calls += 1
        base_energy_cost, energy_penalty_val, distance_penalty_val = 0, 0, 0
        for i in range(NUM_DRONES):
            path = solution["paths"][i]
            drone_energy = 0
            if path:
                for j in range(len(path) - 1):
                    drone_energy += self.env.get_cost(path[j], path[j+1], DRONE_ENERGY_CONSUMPTION[i])
            base_energy_cost += drone_energy
            if drone_energy > DRONE_MAX_ENERGY[i]:
                energy_penalty_val += ENERGY_PENALTY
            if path:
                final_pos = path[-1]
                target_idx = solution["assignments"][i]
                target_pos = self.env.target_points[target_idx]
                dist = np.linalg.norm(np.array(final_pos) - np.array(target_pos))
                distance_penalty_val += dist * DISTANCE_PENALTY_MULTIPLIER
        
        collision_penalty_val = 0
        path_coordinates = []
        for path in solution["paths"]:
            path_coordinates.append({p[:2] for p in path})

        for i in range(NUM_DRONES):
            for j in range(i + 1, NUM_DRONES):
                if not path_coordinates[i].isdisjoint(path_coordinates[j]):
                    collision_penalty_val = COLLISION_PENALTY
                    break
            if collision_penalty_val > 0:
                break
            
        if collision_penalty_val == 0:
            for i in range(NUM_DRONES):
                for j in range(i + 1, NUM_DRONES):
                    path1 = solution["paths"][i]
                    path2 = solution["paths"][j]

                    for k in range(len(path1) - 1):
                        segment1_p1 = path1[k][:2]
                        segment1_p2 = path1[k+1][:2]

                        for l in range(len(path2) - 1):
                            segment2_p1 = path2[l][:2]
                            segment2_p2 = path2[l+1][:2]

                            if (segment1_p1 == segment2_p1 or segment1_p1 == segment2_p2 or
                                segment1_p2 == segment2_p1 or segment1_p2 == segment2_p2):
                                continue
                            
                            if (segment1_p1[0] == segment2_p1[0] and segment1_p1[1] == segment2_p2[1] and
                                segment1_p2[0] == segment2_p2[0] and segment1_p2[1] == segment2_p1[1]):
                                collision_penalty_val = COLLISION_PENALTY
                                break
                            elif (segment1_p1[0] == segment2_p2[0] and segment1_p1[1] == segment2_p1[1] and
                                segment1_p2[0] == segment2_p1[0] and segment1_p2[1] == segment2_p2[1]):
                                collision_penalty_val = COLLISION_PENALTY
                                break
                            elif (segment1_p1[0] == segment2_p1[0] and segment1_p1[1] == segment2_p2[1] and
                                segment1_p2[0] == segment2_p2[0] and segment1_p2[1] == segment2_p1[1]):
                                collision_penalty_val = COLLISION_PENALTY
                                break
                            elif (segment1_p1[0] == segment2_p2[0] and segment1_p1[1] == segment2_p1[1] and
                                segment1_p2[0] == segment2_p1[0] and segment1_p2[1] == segment2_p2[1]):
                                collision_penalty_val = COLLISION_PENALTY
                                break
                        if collision_penalty_val > 0:
                            break
                    if collision_penalty_val > 0:
                        break
        
        total = base_energy_cost + energy_penalty_val + distance_penalty_val + collision_penalty_val
        return {
            "total_fitness": total,
            "base_energy_cost": base_energy_cost,
            "energy_penalty": energy_penalty_val,
            "distance_penalty": distance_penalty_val,
            "collision_penalty": collision_penalty_val,
        }

    def _generate_random_path(self, start, end, nodes_to_avoid=None, other_paths=None):
        if nodes_to_avoid is None: nodes_to_avoid = []
        if other_paths is None: other_paths = []

        all_occupied_xy = set(n[:2] for n in nodes_to_avoid)
        for p in other_paths:
            for node in p:
                all_occupied_xy.add(node[:2])

        path, current_pos = [start], start
        max_path_len = int(GRID_SIZE_X * GRID_SIZE_Y * 0.75)
        current_path_xy = {start[:2]}

        for _ in range(max_path_len):
            if np.linalg.norm(np.array(current_pos[:2]) - np.array(end[:2])) < 1.0:
                break

            neighbors = self.env.get_valid_neighbors(current_pos)
            
            valid_neighbors = [
                n for n in neighbors
                if n[:2] not in all_occupied_xy and n[:2] not in current_path_xy
            ]

            if not valid_neighbors:
                backup_neighbors = [n for n in neighbors if n[:2] not in all_occupied_xy]
                if not backup_neighbors: break
                valid_neighbors = backup_neighbors
            
            if not valid_neighbors: break

            valid_neighbors.sort(key=lambda p: np.linalg.norm(np.array(p) - np.array(end)))
            
            current_pos = valid_neighbors[0] if random.random() < 0.8 else random.choice(valid_neighbors)
            path.append(current_pos)
            current_path_xy.add(current_pos[:2])

        if path[-1] != end:
            path.append(end)
        return path

    def _create_random_solution(self):
        assignments = list(range(NUM_DRONES)); random.shuffle(assignments)
        paths = []
        for i in range(NUM_DRONES):
            start_pos, target_idx = self.env.start_points[i], assignments[i]
            target_pos = self.env.target_points[target_idx]
            new_path = self._generate_random_path(start_pos, target_pos, other_paths=paths)
            paths.append(new_path)
        return {"assignments": assignments, "paths": paths}

    def _mutate_solution(self, solution):
        mutated_sol = copy.deepcopy(solution)
        if random.random() < 0.5 and NUM_DRONES > 1:
            i, j = random.sample(range(NUM_DRONES), 2)
            mutated_sol["assignments"][i], mutated_sol["assignments"][j] = mutated_sol["assignments"][j], mutated_sol["assignments"][i]
        
        drone_to_mutate = random.randrange(NUM_DRONES)
        start_pos = self.env.start_points[drone_to_mutate]
        target_idx = mutated_sol["assignments"][drone_to_mutate]
        target_pos = self.env.target_points[target_idx]

        other_paths = [
            path for idx, path in enumerate(mutated_sol["paths"])
            if idx != drone_to_mutate
        ]
        
        mutated_sol["paths"][drone_to_mutate] = self._generate_random_path(
            start_pos, target_pos, other_paths=other_paths
        )
        return mutated_sol

    def run(self):
        raise NotImplementedError("Este método debe ser implementado en una clase hija")

class GeneticAlgorithm(BaseOptimizer):
    def __init__(self, environment):
        super().__init__(environment)
        self.population = [self._create_random_solution() for _ in range(POPULATION_SIZE)]
    def _selection(self, population_with_fitness):
        selected = []
        for _ in range(len(self.population)):
            tournament = random.sample(population_with_fitness, TOURNAMENT_SIZE)
            winner = min(tournament, key=lambda x: x[1]['total_fitness'])
            selected.append(winner[0])
        return selected
    def _crossover(self, parent1, parent2):
        if random.random() > CROSSOVER_RATE: return copy.deepcopy(parent1), copy.deepcopy(parent2)
        child1, child2 = {"assignments": [], "paths": []}, {"assignments": [], "paths": []}
        start, end = sorted(random.sample(range(NUM_DRONES), 2))
        p1_genes, p2_genes = parent1["assignments"][start:end], parent2["assignments"][start:end]
        p1_rem = [g for g in parent2["assignments"] if g not in p1_genes]
        p2_rem = [g for g in parent1["assignments"] if g not in p2_genes]
        child1["assignments"] = p1_rem[:start] + p1_genes + p1_rem[start:]
        child2["assignments"] = p2_rem[:start] + p2_genes + p2_rem[start:]
        
        paths1, paths2 = [], []
        for i in range(NUM_DRONES):
            c1_target = self.env.target_points[child1["assignments"][i]]
            c2_target = self.env.target_points[child2["assignments"][i]]
            start_pos = self.env.start_points[i]
            paths1.append(self._generate_random_path(start_pos, c1_target, other_paths=paths1))
            paths2.append(self._generate_random_path(start_pos, c2_target, other_paths=paths2))
        child1["paths"], child2["paths"] = paths1, paths2
        
        return child1, child2
    def run(self):
        gen_counter = 0
        while self.total_fitness_calls < MAX_FITNESS_CALLS:
            population_with_fitness = [(ind, self.calculate_fitness(ind)) for ind in self.population]
            current_best_ind, current_best_fitness_dict = min(population_with_fitness, key=lambda x: x[1]['total_fitness'])
            current_best_fitness = current_best_fitness_dict['total_fitness']
            if current_best_fitness < self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_solution = copy.deepcopy(current_best_ind)
                self.best_fitness_breakdown = current_best_fitness_dict
            self.fitness_history.append(self.best_fitness)
            selected_parents = self._selection(population_with_fitness)
            next_population = [self.best_solution]
            while len(next_population) < POPULATION_SIZE:
                p1, p2 = random.sample(selected_parents, 2)
                c1, c2 = self._crossover(p1, p2)
                next_population.append(self._mutate_solution(c1))
                if len(next_population) < POPULATION_SIZE:
                    next_population.append(self._mutate_solution(c2))
            self.population = next_population
            gen_counter += 1
            if gen_counter % 20 == 0: print(f"GA Gen: {gen_counter}, Calls: {self.total_fitness_calls}/{MAX_FITNESS_CALLS}, Fitness: {self.best_fitness:.2f}")
        self.iterations_run = gen_counter


class SimulatedAnnealing(BaseOptimizer):
    def __init__(self, environment):
        super().__init__(environment)
        self.temperature = INITIAL_TEMPERATURE
    def run(self):
        current_solution = self._create_random_solution()
        current_fitness_dict = self.calculate_fitness(current_solution)
        current_fitness = current_fitness_dict['total_fitness']
        self.best_solution = copy.deepcopy(current_solution)
        self.best_fitness = current_fitness
        self.best_fitness_breakdown = current_fitness_dict
        step = 0
        while self.total_fitness_calls < MAX_FITNESS_CALLS:
            neighbor_solution = self._mutate_solution(current_solution)
            neighbor_fitness_dict = self.calculate_fitness(neighbor_solution)
            neighbor_fitness = neighbor_fitness_dict['total_fitness']
            if neighbor_fitness < current_fitness:
                current_fitness = neighbor_fitness
                current_solution = neighbor_solution
                if neighbor_fitness < self.best_fitness:
                    self.best_fitness = neighbor_fitness
                    self.best_solution = copy.deepcopy(neighbor_solution)
                    self.best_fitness_breakdown = neighbor_fitness_dict
            else:
                acceptance_prob = math.exp((current_fitness - neighbor_fitness) / self.temperature)
                if random.random() < acceptance_prob:
                    current_fitness = neighbor_fitness
                    current_solution = neighbor_solution
            self.temperature *= COOLING_RATE
            self.fitness_history.append(self.best_fitness)
            step += 1
            if step % 500 == 0: print(f"SA Step: {step}, Calls: {self.total_fitness_calls}/{MAX_FITNESS_CALLS}, Fitness: {self.best_fitness:.2f}")
        self.iterations_run = step

class ParticleSwarmOptimization(BaseOptimizer):
    def __init__(self, environment):
        super().__init__(environment)
        self.swarm = []
        for _ in range(SWARM_SIZE):
            position = self._create_random_solution()
            self.swarm.append({'position': position, 'pbest_position': copy.deepcopy(position), 'pbest_fitness': float('inf')})
    
    def _update_particle_position(self, particle):
        new_pos = copy.deepcopy(particle['position'])
        
        if random.random() < COGNITIVE_WEIGHT / (COGNITIVE_WEIGHT + SOCIAL_WEIGHT):
            source_assignments = particle['pbest_position']['assignments']
        else:
            source_assignments = self.best_solution['assignments']
    
        if random.random() > INERTIA and NUM_DRONES > 1:
            i, j = random.sample(range(NUM_DRONES), 2)
            new_pos['assignments'][i], new_pos['assignments'][j] = source_assignments[i], source_assignments[j]
            
            counts = {item: new_pos['assignments'].count(item) for item in new_pos['assignments']}
            duplicates = {k for k, v in counts.items() if v > 1}
            missing = set(range(NUM_DRONES)) - set(new_pos['assignments'])
            for dup_val in duplicates:
                dup_indices = [idx for idx, val in enumerate(new_pos['assignments']) if val == dup_val]
                if missing: new_pos['assignments'][dup_indices[0]] = missing.pop()
    
        new_paths = []
        for i in range(NUM_DRONES):
            start_pos, target_idx = self.env.start_points[i], new_pos["assignments"][i]
            target_pos = self.env.target_points[target_idx]
            path = self._generate_random_path(start_pos, target_pos, other_paths=new_paths)
            new_paths.append(path)
        new_pos["paths"] = new_paths
        return new_pos

    def run(self):
        gen_counter = 0
        while self.total_fitness_calls < MAX_FITNESS_CALLS:
            for particle in self.swarm:
                current_fitness_dict = self.calculate_fitness(particle['position'])
                current_fitness = current_fitness_dict['total_fitness']
                if current_fitness < particle['pbest_fitness']:
                    particle['pbest_fitness'], particle['pbest_position'] = current_fitness, copy.deepcopy(particle['position'])
                if current_fitness < self.best_fitness:
                    self.best_fitness, self.best_solution, self.best_fitness_breakdown = current_fitness, copy.deepcopy(particle['position']), current_fitness_dict
            self.fitness_history.append(self.best_fitness)
            
            for particle in self.swarm:
                particle['position'] = self._update_particle_position(particle)
            
            gen_counter += 1
            if gen_counter % 10 == 0:
                print(f"PSO Gen: {gen_counter}, Calls: {self.total_fitness_calls}/{MAX_FITNESS_CALLS}, Fitness: {self.best_fitness:.2f}")
        self.iterations_run = gen_counter


# --- 4. ВИЗУАЛИЗАЦИЯ И ЗАПУСК ---
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def visualize_paths(env, solution, title):
    fig = plt.figure(figsize=(20, 9))
    fig.suptitle(title, fontsize=16)

    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    x_grid, y_grid = np.meshgrid(np.arange(GRID_SIZE_X), np.arange(GRID_SIZE_Y), indexing='ij')
    ax1.plot_surface(x_grid, y_grid, env.grid, cmap='terrain', alpha=0.6, rcount=100, ccount=100)

    # Define high-contrast color palette
    colors = ['black', '#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    linestyles = ['-', '--', '-.', ':', (0, (3, 5, 1, 5))]
    markers = ['o', 's', 'D', '^', 'v']

    for i in range(NUM_DRONES):
        if i < len(solution["paths"]) and solution["paths"][i]:
            path = np.array(solution["paths"][i])
            ax1.plot(path[:, 0], path[:, 1], path[:, 2] + 0.5,
                     color=colors[i % len(colors)],
                     linestyle=linestyles[i % len(linestyles)],
                     marker=markers[i % len(markers)],
                     markersize=4,
                     linewidth=3,
                     label=f'Robot {i}')

    starts, targets = np.array(env.start_points), np.array(env.target_points)
    ax1.scatter(starts[:, 0], starts[:, 1], starts[:, 2] + 1,
                c='black', s=500, marker='^', label='Start Points', depthshade=False, zorder=10)
    ax1.scatter(targets[:, 0], targets[:, 1], targets[:, 2] + 1,
                c='red', s=550, marker='X', label='Target Points', depthshade=False, zorder=10)

    ax1.set_title("3D Path Visualization")
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Height')
    ax1.legend()
    ax1.view_init(elev=30, azim=-115)

    ax2 = fig.add_subplot(1, 2, 2)
    contour = ax2.contourf(x_grid.T, y_grid.T, env.grid.T, cmap='terrain', levels=15)
    plt.colorbar(contour, ax=ax2, label='Terrain Height')

    for i in range(NUM_DRONES):
        if i < len(solution["paths"]) and solution["paths"][i]:
            path = np.array(solution["paths"][i])
            ax2.plot(path[:, 0], path[:, 1],
                     color=colors[i % len(colors)],
                     linestyle=linestyles[i % len(linestyles)],
                     marker=markers[i % len(markers)],
                     markersize=12,
                     linewidth=4,
                     label=f'Robot {i}')

    ax2.scatter(starts[:, 0], starts[:, 1],
                c='black', s=700, marker='^', edgecolors='white', label='Start Points', zorder=10)
    ax2.scatter(targets[:, 0], targets[:, 1],
                c='red', s=750, marker='X', label='Target Points', zorder=10)

    # Custom legend with styles and larger markers
    legend_elements = [
        Line2D([0], [0], color='black', marker='^', linestyle='None', markersize=10, label='Start Points'),
        Line2D([0], [0], color='red', marker='X', linestyle='None', markersize=12, label='Target Points')
    ]

    for i in range(NUM_DRONES):
        legend_elements.append(
            Line2D(
                [0], [0],
                color=colors[i % len(colors)],
                linestyle=linestyles[i % len(linestyles)],
                marker=markers[i % len(markers)],
                linewidth=1.5,         # thinner in legend
                markersize=5,          # larger for visibility
                label=f'Robot {i}'
            )
        )

    ax2.legend(handles=legend_elements, loc='upper right')
    ax2.set_title("2D Top-Down View")
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_xticks(np.arange(0, GRID_SIZE_X, 2))
    ax2.set_yticks(np.arange(0, GRID_SIZE_Y, 2))
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.set_aspect('equal', adjustable='box')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def visualize_comparison(*results):
    plt.figure(figsize=(14, 6)); colors = ['black', '#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    plt.subplot(1, 2, 1)
    for i, (name, history, calls, _) in enumerate(results):
        steps = np.linspace(0, calls, len(history))
        plt.plot(steps, history, label=name, color=colors[i % len(colors)])
    plt.title('Convergence: Fitness vs. Function Calls'); plt.xlabel('Fitness Function Calls'); plt.ylabel('Best Fitness (Cost)'); plt.legend(); plt.grid(True); plt.yscale('log')
    plt.subplot(1, 2, 2)
    names = [r[0] for r in results]; final_fitness = [r[1][-1] if r[1] else float('inf') for r in results]; iterations = [r[3] for r in results]
    bars = plt.bar(names, final_fitness, color=colors[:len(names)])
    plt.title('Final Best Fitness'); plt.ylabel('Fitness (Cost)')
    for i, bar in enumerate(bars):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, f'Iter: {iterations[i]}', va='bottom', ha='center')
    plt.tight_layout(); plt.show()




MAX_FITNESS_CALLS = 10000

# Параметры среды
GRID_SIZE_X, GRID_SIZE_Y, GRID_MAX_HEIGHT = 35, 35, 10
NOISE_SCALE, HEIGHT_COST_MULTIPLIER = 0.075, 1.5

NUM_DRONES = 6 # Это значение будет обновлено в классе Environment

DRONE_MAX_ENERGY = [150.0, 160.0, 140.0, 170.0, 180.0, 130.0, 190.0, 200.0]
DRONE_ENERGY_CONSUMPTION = [1.0, 1.1, 0.9, 1.2, 1.05, 0.95, 1.15, 1.25]

# Параметры для ГА
POPULATION_SIZE = 50
MUTATION_RATE, CROSSOVER_RATE, TOURNAMENT_SIZE = 0.3, 0.8, 5

# Параметры для Lamarckian GA (с новыми значениями для поддержки новых эвристик)
LGA_IMPROVEMENT_RATE = 0.4
LGA_IMPROVEMENT_ATTEMPTS = 2

# Параметры для SA
INITIAL_TEMPERATURE, COOLING_RATE = 20000.0, 0.5

# Параметры для PSO
SWARM_SIZE = 50
INERTIA, COGNITIVE_WEIGHT, SOCIAL_WEIGHT = 0.5, 1.5, 1.5

# Усиленные штрафы
COLLISION_PENALTY = 1e10
ENERGY_PENALTY = 1e10
DISTANCE_PENALTY_MULTIPLIER = 100


# --- 2. БАЗОВЫЕ КЛАССЫ И АЛГОРИТМЫ ---
class LamarckianGA(GeneticAlgorithm):
    # --- ЭТОТ КЛАСС ОБНОВЛЕН ---
    def __init__(self, environment):
        super().__init__(environment)
        # Список эвристик для локального улучшения
        self.heuristics = [
            self._h_random_reroute,
            self._h_costly_segment_reroute,
            self._h_straighten_path,
            self._h_remove_and_rebuild
        ]

    # Эвристика 1: Полная перестройка случайного пути
    def _h_random_reroute(self, individual):
        drone_idx = random.randrange(NUM_DRONES)
        other_paths = [p for i, p in enumerate(individual["paths"]) if i != drone_idx]
        start_pos = self.env.start_points[drone_idx]
        target_pos = self.env.target_points[individual["assignments"][drone_idx]]
        individual["paths"][drone_idx] = self._generate_random_path(start_pos, target_pos, other_paths=other_paths)
        return individual

    # Эвристика 2: Перестройка самого дорогого сегмента
    def _h_costly_segment_reroute(self, individual):
        max_cost, drone_idx, segment_idx = -1, -1, -1
        for i in range(NUM_DRONES):
            path = individual["paths"][i]
            if len(path) < 2: continue
            for j in range(len(path) - 1):
                cost = self.env.get_cost(path[j], path[j+1], DRONE_ENERGY_CONSUMPTION[i])
                if cost > max_cost:
                    max_cost, drone_idx, segment_idx = cost, i, j
        if drone_idx == -1 or segment_idx == 0: return individual
        path = individual["paths"][drone_idx]
        reroute_start_node = path[segment_idx]
        original_target_node = path[-1]
        new_path_prefix = path[:(segment_idx + 1)]
        other_paths = [p for i, p in enumerate(individual["paths"]) if i != drone_idx]
        new_segment = self._generate_random_path(reroute_start_node, original_target_node, other_paths=other_paths)
        individual["paths"][drone_idx] = new_path_prefix + new_segment[1:]
        return individual

    # Эвристика 3: "Выпрямление" пути для удаления зигзагов
    def _h_straighten_path(self, individual):
        drone_idx = random.randrange(NUM_DRONES)
        path = individual["paths"][drone_idx]
        if len(path) < 3: return individual
        other_paths_xy = {node[:2] for i, p in enumerate(individual["paths"]) if i != drone_idx for node in p}
        made_change = True
        while made_change:
            made_change = False
            if len(path) < 3: break
            i = 0
            while i < len(path) - 2:
                p_prev, p_next = path[i], path[i+2]
                dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
                if max(abs(dx), abs(dy)) == 1 and p_next[:2] not in other_paths_xy:
                    path.pop(i + 1)
                    made_change = True
                else:
                    i += 1
        individual["paths"][drone_idx] = path
        return individual

    # Эвристика 4: Удаление случайной точки и перестройка пути
    def _h_remove_and_rebuild(self, individual):
        drone_idx = random.randrange(NUM_DRONES)
        path = individual["paths"][drone_idx]
        if len(path) < 4: return individual
        point_to_remove_idx = random.randint(1, len(path) - 2)
        reroute_start_node = path[point_to_remove_idx - 1]
        original_target_node = path[-1]
        new_path_prefix = path[:point_to_remove_idx]
        other_paths = [p for i, p in enumerate(individual["paths"]) if i != drone_idx]
        new_segment = self._generate_random_path(reroute_start_node, original_target_node, other_paths=other_paths)
        individual["paths"][drone_idx] = new_path_prefix + new_segment[1:]
        return individual

    def run(self):
        gen_counter = 0
        while self.total_fitness_calls < MAX_FITNESS_CALLS:
            population_with_fitness = [(ind, self.calculate_fitness(ind)) for ind in self.population]
            current_best_ind, current_best_fitness_dict = min(population_with_fitness, key=lambda x: x[1]['total_fitness'])
            current_best_fitness = current_best_fitness_dict['total_fitness']

            if current_best_fitness < self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_solution = copy.deepcopy(current_best_ind)
                self.best_fitness_breakdown = current_best_fitness_dict
            
            self.fitness_history.append(self.best_fitness)
            selected_parents = self._selection(population_with_fitness)
            next_population = [self.best_solution]
            
            while len(next_population) < POPULATION_SIZE and self.total_fitness_calls < MAX_FITNESS_CALLS:
                p1, p2 = random.sample(selected_parents, 2)
                child, _ = self._crossover(p1, p2)
                mutated_child = self._mutate_solution(child)
                
                if random.random() < LGA_IMPROVEMENT_RATE:
                    improved_child = copy.deepcopy(mutated_child)
                    for _ in range(LGA_IMPROVEMENT_ATTEMPTS):
                        heuristic_to_apply = self._h_straighten_path


                        
                        improved_child = heuristic_to_apply(improved_child)
                    
                    fitness_mutated = self.calculate_fitness(mutated_child)
                    fitness_improved = self.calculate_fitness(improved_child)
                    
                    if fitness_improved['total_fitness'] < fitness_mutated['total_fitness']:
                        next_population.append(improved_child)
                    else:
                        next_population.append(mutated_child)
                else:
                    next_population.append(mutated_child)

            self.population = next_population[:POPULATION_SIZE]
            gen_counter += 1
            if gen_counter % 10 == 0: print(f"LGA Gen: {gen_counter}, Calls: {self.total_fitness_calls}/{MAX_FITNESS_CALLS}, Fitness: {self.best_fitness:.2f}")
        
        self.iterations_run = gen_counter


if __name__ == '__main__':
    my_start_points_4_drones = [
        (1, 5, 0),
        (1, 10, 0),
        (1, 17, 0),
        (1, 25, 0),
        (1, 31, 0)
    ]
    my_target_points_4_drones = [
        (GRID_SIZE_X - 2, 7, 0),
        (GRID_SIZE_X - 2, 12, 0),
        (GRID_SIZE_X - 2, 16, 0),
        (GRID_SIZE_X - 2, 24, 0),
        (GRID_SIZE_X - 2, 28, 0)
    ]
    start_points_for_env = my_start_points_4_drones
    target_points_for_env = my_target_points_4_drones

    shared_env = Environment(custom_start_points=start_points_for_env,
                             custom_target_points=target_points_for_env)
    
    all_results = []
    algorithms = {
        "GA": GeneticAlgorithm,
        "Lamarckian GA": LamarckianGA,
        "SA": SimulatedAnnealing,
        "PSO": ParticleSwarmOptimization
    }

    for name, algo_class in algorithms.items():
        print(f"\n--- Running {name} ---")
        env_copy = copy.deepcopy(shared_env) 
        optimizer = algo_class(env_copy)
        optimizer.run()
        
        print(f"--- {name} Finished ---")
        print(f"Total Iterations/Generations: {optimizer.iterations_run}")
        print(f"Total Fitness Calls:          {optimizer.total_fitness_calls}")
        print(f"Best Fitness Found:           {optimizer.best_fitness:.2f}")

        if optimizer.best_fitness_breakdown:
            print("\n--- Final Cost Breakdown ---")
            breakdown = optimizer.best_fitness_breakdown
            print(f"  Base Energy Cost:     {breakdown['base_energy_cost']:.2f}")
            print(f"  Distance Penalty:     {breakdown['distance_penalty']:.2f}")
            print(f"  Energy Limit Penalty: {breakdown['energy_penalty']:,.0f}")
            print(f"  Collision Penalty:    {breakdown['collision_penalty']:,.0f}")
            print("---------------------------------")
            print(f"  Total Fitness:        {breakdown['total_fitness']:.2f}")

            # ИЗМЕНЕНИЕ: Добавляем результат в итоговое сравнение, только если нет штрафа за коллизии
            if breakdown['collision_penalty'] == 0:
                all_results.append((name, optimizer.fitness_history, optimizer.total_fitness_calls, optimizer.iterations_run))
                print(f"--- {name} добавлен в итоговое сравнение (нет коллизий). ---")
            else:
                print(f"\n!!! {name} исключен из итогового сравнения из-за штрафа за коллизии. !!!\n")
        
        else:
             print(f"Для {name} отсутствует информация о лучшем решении.")

        if optimizer.best_solution:
            visualize_paths(shared_env, optimizer.best_solution, f"Final Paths - {name} (Fitness: {optimizer.best_fitness:.2f})")
        else:
            print(f"Не удалось найти решение для {name} для визуализации.")

    print("\n--- Generating Final Comparison ---")
    if all_results:
        visualize_comparison(*all_results)
    else:
        print("Ни один из алгоритмов не нашел решения без коллизий. Сравнительная визуализация пропущена.")