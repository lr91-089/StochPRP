# -*- coding: utf-8 -*-
"""
Created on Wed May 28 11:32:12 2025

@author: Luis Rocha
"""

import networkx as nx
import numpy as np
from itertools import combinations
import random
from typing import List, Tuple, Dict
import time

class VehicleRouteOptimizer:
    def __init__(self, distances: Dict[Tuple[int, int, int], float]):
        """
        Initialize with distance matrix c[i,j,k]
        distances: dict with keys (i,j,k) and values as distances
        """
        self.distances = distances
        
    def extract_customers_by_vehicle_period(self, z_solution: List[Tuple[int, int, int]]) -> Dict[Tuple[int, int], List[int]]:
        """
        Extract customers assigned to each vehicle in each period
        Returns: {(period, vehicle): [list of customers]}
        """
        vehicle_customers = {}
        
        for customer, period, vehicle in z_solution:
            key = (period, vehicle)
            if key not in vehicle_customers:
                vehicle_customers[key] = []
            vehicle_customers[key].append(customer)
        
        return vehicle_customers
    
    def get_distance(self, i: int, j: int, k: int) -> float:
        """Get distance between customers i and j for vehicle k"""
        if (i, j, k) in self.distances:
            return self.distances[(i, j, k)]
        elif i==j:
            return 0.0
        else:
            # If distance not found, return a large value or raise error
            return float('inf')
    
    def christofides_route(self, customers: List[int], vehicle: int, depot: int = 0) -> Tuple[List[int], float]:
        """
        Generate route using Christofides algorithm via NetworkX
        """
        if not customers:
            return [depot], 0.0
        
        # Include depot in the customer list
        all_nodes = [depot] + customers
        
        # Create complete graph with distances
        G = nx.Graph()
        for i in range(len(all_nodes)):
            for j in range(i + 1, len(all_nodes)):
                node_i, node_j = all_nodes[i], all_nodes[j]
                dist = self.get_distance(node_i, node_j, vehicle)
                if dist != float('inf'):
                    G.add_edge(node_i, node_j, weight=dist)
        
        try:
            # Use NetworkX's Christofides algorithm
            route = nx.algorithms.approximation.christofides(
                G
            )
            
            # Calculate total distance
            total_distance = 0
            for i in range(len(route)):
                curr = route[i]
                next_node = route[(i + 1) % len(route)]
                total_distance += self.get_distance(curr, next_node, vehicle)
            
            return list(route), total_distance
            
        except Exception as e:
            print(f"Christofides failed for vehicle {vehicle}: {e}")
            # Fallback to nearest neighbor
            return self.nearest_neighbor_route(customers, vehicle, depot)
    
    def nearest_neighbor_route(self, customers: List[int], vehicle: int, depot: int = 0) -> Tuple[List[int], float]:
        """
        Faster heuristic: Nearest Neighbor algorithm
        """
        if not customers:
            return [depot], 0.0
        
        unvisited = set(customers)
        route = [depot]
        current = depot
        total_distance = 0
        
        while unvisited:
            nearest = min(unvisited, key=lambda x: self.get_distance(current, x, vehicle))
            route.append(nearest)
            total_distance += self.get_distance(current, nearest, vehicle)
            current = nearest
            unvisited.remove(nearest)
        
        # Return to depot
        route.append(depot)
        total_distance += self.get_distance(current, depot, vehicle)
        
        return route, total_distance
    
    def two_opt_improvement(self, route: List[int], vehicle: int) -> Tuple[List[int], float]:
        """
        Improve route using 2-opt local search
        """
        def calculate_route_distance(r):
            dist = 0
            for i in range(len(r) - 1):
                dist += self.get_distance(r[i], r[i + 1], vehicle)
            return dist
        
        best_route = route[:]
        best_distance = calculate_route_distance(best_route)
        improved = True
        
        while improved:
            improved = False
            for i in range(1, len(route) - 2):
                for j in range(i + 1, len(route)):
                    if j - i == 1: continue  # Skip adjacent edges
                    
                    # Create new route by reversing segment between i and j
                    new_route = route[:i] + route[i:j][::-1] + route[j:]
                    new_distance = calculate_route_distance(new_route)
                    
                    if new_distance < best_distance:
                        best_route = new_route[:]
                        best_distance = new_distance
                        route = new_route[:]
                        improved = True
                        break
                if improved:
                    break
        
        return best_route, best_distance
    
    def generate_all_routes(self, z_solution: List[Tuple[int, int, int]], 
                          method: str = 'christofides', 
                          improve_with_2opt: bool = True) -> Dict[Tuple[int, int], Tuple[List[int], float]]:
        """
        Generate routes for all vehicle-period combinations
        
        Args:
            z_solution: List of (customer, period, vehicle) tuples
            method: 'christofides' or 'nearest_neighbor'
            improve_with_2opt: Whether to improve routes with 2-opt
        
        Returns:
            Dictionary with (period, vehicle) as keys and (route, distance) as values
        """
        vehicle_customers = self.extract_customers_by_vehicle_period(z_solution)
        routes = {}
        
        print(f"Generating routes using {method} method...")
        start_time = time.time()
        
        for (period, vehicle), customers in vehicle_customers.items():
            print(f"Processing Period {period}, Vehicle {vehicle}: {len(customers)} customers")
            
            if method == 'christofides':
                route, distance = self.christofides_route(customers, vehicle)
            else:  # nearest_neighbor
                route, distance = self.nearest_neighbor_route(customers, vehicle)
            
            # Improve with 2-opt if requested
            if improve_with_2opt and len(customers) > 2:
                route, distance = self.two_opt_improvement(route, vehicle)
            
            #routes[(period, vehicle)] = (route, distance)
            node_i = route[1]
            node_j = route[-2]
            #if node_i > node_j:
                #route = list(reversed(route))
            routes[(period, vehicle)] = (route, distance)
            print(f"  Route: {route}")
            print(f"  Distance: {distance:.2f}")
        
        end_time = time.time()
        print(f"\nTotal computation time: {end_time - start_time:.2f} seconds")
        
        return routes

# Example usage and demonstration
def create_sample_distances(max_customer: int = 10, max_vehicle: int = 6) -> Dict[Tuple[int, int, int], float]:
    """Create sample distance matrix for demonstration"""
    distances = {}
    np.random.seed(42)  # For reproducible results
    
    for k in range(1, max_vehicle + 1):  # vehicles 1 to max_vehicle
        for i in range(max_customer + 1):  # customers 0 to max_customer (0 is depot)
            for j in range(i + 1, max_customer + 1):
                # Generate random distances with some vehicle-specific variation
                base_distance = np.random.uniform(10, 100)
                vehicle_factor = 1 + (k - 1) * 0.1  # Slight variation per vehicle
                distance = base_distance * vehicle_factor
                distances[(i, j, k)] = distance
    
    return distances

# Main execution
"""
if __name__ == "__main__":
    # Your solution data
    z_solution = [(1, 6, 2), (2, 5, 1), (3, 6, 2), (4, 6, 2), (5, 3, 2), (5, 5, 2), (6, 3, 1), (6, 5, 1), (7, 3, 2), (8, 2, 1), (8, 5, 2), (9, 2, 1), (9, 5, 2), (10, 2, 2), (10, 5, 2)]
    
    # Create sample distances (replace with your actual distance data)
    distances = create_sample_distances()
    
    # Initialize optimizer
    optimizer = VehicleRouteOptimizer(distances)
    
    # Generate routes using Christofides
    print("=== CHRISTOFIDES ALGORITHM ===")
    christofides_routes = optimizer.generate_all_routes(
        z_solution, 
        method='christofides', 
        improve_with_2opt=True
    )
    
    print("\n" + "="*50)
    
    # Generate routes using Nearest Neighbor (faster heuristic)
    print("=== NEAREST NEIGHBOR HEURISTIC ===")
    nn_routes = optimizer.generate_all_routes(
        z_solution, 
        method='nearest_neighbor', 
        improve_with_2opt=True
    )
    
    # Compare results
    print("\n=== COMPARISON ===")
    total_christofides = sum(distance for _, distance in christofides_routes.values())
    total_nn = sum(distance for _, distance in nn_routes.values())
    
    print(f"Total distance (Christofides): {total_christofides:.2f}")
    print(f"Total distance (Nearest Neighbor): {total_nn:.2f}")
    print(f"Difference: {abs(total_christofides - total_nn):.2f}")
    print(f"NN vs Christofides: {(total_nn/total_christofides - 1)*100:.1f}% difference")"""