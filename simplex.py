import numpy as np
import json
import csv
import sys
import os

class SimplexSolver:
    # Simplex solver codw
    # maximization problems of the form:
    # max c^T x subject to Ax <= b, x >= 0
    
    def __init__(self, c, A, b):
        # c: objective function coefficients
        # A: constraint matrix (m x n)
        # b: right-hand side values
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)
        
        self.m, self.n = self.A.shape
        self.tableau = None
        self.basis = None
        self.iteration = 0
        self.max_iterations = 100
        
    # Initial tableau
    def create_initial_tableau(self):
        # Adding slack variables (identity matrix)
        tableau = np.hstack([self.A, np.eye(self.m), self.b.reshape(-1, 1)])
        
        # Adding objective function row
        obj_row = np.hstack([-self.c, np.zeros(self.m), [0]])
        
        self.tableau = np.vstack([tableau, obj_row])
        
        # Initial basis, slack variables
        self.basis = list(range(self.n, self.n + self.m))
        
    # Entering var
    def find_entering_variable(self):
        obj_row = self.tableau[-1, :-1]
        
        # Finding most negative coefficient in the objective row
        entering_col = np.argmin(obj_row)
        
        # If all coeffs are non-negative, then optimal solution found
        if obj_row[entering_col] >= -1e-10:
            return -1
            
        return entering_col
    
    # Leaving var
    def find_leaving_variable(self, entering_col):
        ratios = []
        
        for i in range(self.m):
            if self.tableau[i, entering_col] > 1e-10:
                ratio = self.tableau[i, -1] / self.tableau[i, entering_col]
                ratios.append((ratio, i))
            else:
                ratios.append((float('inf'), i))
        
        # Finding minimum non-negative ratio
        valid_ratios = [(r, i) for r, i in ratios if r >= 0]
        
        if not valid_ratios:
            return -1  # <- unbounded
            
        min_ratio, leaving_row = min(valid_ratios)
        return leaving_row
    
    def pivot(self, entering_col, leaving_row):
        # Pivot
        pivot_element = self.tableau[leaving_row, entering_col]
        
        # Dividing pivot row by pivot element
        self.tableau[leaving_row, :] /= pivot_element
        
        # Eliminating entering column in other rows
        for i in range(self.m + 1):
            if i != leaving_row:
                factor = self.tableau[i, entering_col]
                self.tableau[i, :] -= factor * self.tableau[leaving_row, :]
        
        # Then updating the basis
        self.basis[leaving_row] = entering_col
        
    # Just printing the table
    def print_tableau(self):
        print(f"Iteration {self.iteration}")
        
        headers = [f"x{i+1}" for i in range(self.n + self.m)] + ["RHS"]
        print(f"{'Basis':<8}", end="")
        for h in headers:
            print(f"{h:>10}", end="")
        print()
        print("-" * 80)
        
        for i in range(self.m):
            basis_var = f"x{self.basis[i]+1}"
            print(f"{basis_var:<8}", end="")
            for j in range(self.n + self.m + 1):
                print(f"{self.tableau[i, j]:>10.3f}", end="")
            print()
        
        print(f"{'Z':<8}", end="")
        for j in range(self.n + self.m + 1):
            print(f"{self.tableau[-1, j]:>10.3f}", end="")
        print("\n")
    
    def solve(self, verbose=True):
        # Solving the problem and outputing into json file
        self.create_initial_tableau()
        
        if verbose:
            self.print_tableau()
        
        while self.iteration < self.max_iterations:
            entering_col = self.find_entering_variable()
            
            if entering_col == -1:
                solution = self.extract_solution()
                objective_value = self.tableau[-1, -1]
                
                if verbose:
                    print("OPTIMAL SOLUTION WAS FOUND")
                    print(f"Objective Value (Z*): {objective_value:.6f}")
                    print(f"Solution (x*):")
                    for i, val in enumerate(solution):
                        print(f"  x{i+1} = {val:.6f}")
                    print(f"Iterations: {self.iteration}")
                
                return {
                    'status': 'optimal',
                    'solution': solution.tolist(),
                    'objective_value': objective_value,
                    'iterations': self.iteration
                }
            
            leaving_row = self.find_leaving_variable(entering_col)
            
            if leaving_row == -1:
                if verbose:
                    print("\nProblem is UNBOUNDED")
                return {
                    'status': 'unbounded',
                    'solution': None,
                    'objective_value': float('inf'),
                    'iterations': self.iteration
                }
            
            if verbose:
                print(f"Entering variable: x{entering_col+1}")
                print(f"Leaving variable: x{self.basis[leaving_row]+1}")
            
            self.pivot(entering_col, leaving_row)
            self.iteration += 1
            
            if verbose:
                self.print_tableau()
        
        if verbose:
            print("\nMaximum iterations reached")
        return {
            'status': 'error',
            'solution': None,
            'objective_value': None,
            'iterations': self.iteration
        }
    
    def extract_solution(self):
        # Extracts the solution from the final tableau
        solution = np.zeros(self.n)
        
        for i in range(self.m):
            if self.basis[i] < self.n:
                solution[self.basis[i]] = self.tableau[i, -1]
        
        return solution

# read json csv 
def read_json_input(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    
    return data['c'], data['A'], data['b']


def read_csv_input(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    
    lines = content.strip().split('\n')
    
    first_row = lines[0].replace(',', ' ').split()
    c = [float(x) for x in first_row if x.strip()]
    
    A = []
    b = []
    for line in lines[1:]:
        values = line.replace(',', ' ').split()
        if values:
            row_floats = [float(x) for x in values]
            A.append(row_floats[:-1])
            b.append(row_floats[-1])
    
    return c, A, b


def save_json_output(result, filename='output.json'):
    with open(filename, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nResult saved to {filename}")


if __name__ == "__main__":
        script_dir = os.path.dirname(os.path.abspath(__file__))
        input_file = os.path.join(script_dir, 'input_file.json') # input_file.csv
        output_file = os.path.join(script_dir, 'output.json')
        
        print(f"\nReading from: {input_file}")
        c, A, b = read_json_input(input_file) # read_csv_input

        solver = SimplexSolver(c, A, b)
        result = solver.solve(verbose=True)
        
        save_json_output(result, output_file)
    
else:
        print("\nNo input file provided. Running an example problem:")
        
        c = [6, 8, 10] 
        A = [
            [2, 3, 5],   
            [4, 2, 5],  
            [3, 2, 4]    
        ]
        b = [150, 180, 160]
        
        print("\nExample Problem:")
        print("Maximize Z = 6S + 8M + 10L")
        print("Subject to:")
        print("  2S + 3M + 5L <= 150")
        print("  4S + 2M + 5L <= 180")
        print("  3S + 2M + 4L <= 160")
        print("  S, M, L >= 0")
        
        solver = SimplexSolver(c, A, b)
        result = solver.solve(verbose=True)
        
        save_json_output(result)