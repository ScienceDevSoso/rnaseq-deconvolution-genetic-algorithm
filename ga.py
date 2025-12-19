#ga_deconvolution_optionA.py
#simple option a: run the ga separately for each sample col.
#
#linear algebra core:
# m_predicted = H @ x
#
#where:
# H is genes x celltypes (ref matrix)
# x is the solution (proportions that sum to 1)
# M is the observed data (genes x 1 sample)
#
#fitness logic:
# we calc mean squared error (mse) between predict and real data
# fitness = 1 / (1 + mse) -> higher is better

import random #for random numbers (mutation, selection)
import csv #for reading writing tsv files
import os #for making folders
import matplotlib.pyplot as plt #for plotting graphs

#config (defaults)

POP_SIZE = 100 #how many solutions (individuals) we have at once
GENERATIONS = 200 #how many times we evolve the population
ELITISM_COUNT = 2 #we save the top 2 best ones so they dont die

TOURNAMENT_K = 4 #how many random people fight to be a parent
ALPHA = 0.5 #blend factor for crossover (0.5 means 50/50 split)

MUTATION_RATE = 0.10 #10% chance that a gene mutates
STEP_SIZE = 0.1 #if it mutates, it changes by +/- 0.1

BASE_SEED = 123 #seed so results are same every time we run it

M_PATH = "gene_sample_TPM.tsv"       #Gene x sample  (this is M)
H_PATH = "gene_celltype_TPM.tsv"     #gene x cellType (this is H)

OUT_X_PATH = "best_X.tsv" #where to save the final answer
OUT_DIR = "ga_outputs" #folder to save the plots in

#plotting settings
PLOT_EVERY_SAMPLE = True
PLOT_LIMIT = 20 #only plot first 20 samples if flag is false

#individual class (the solution)
class Individual:
    """
    Represents a single candidate solution in the genetic algorithm.
    
    Attributes:
        genes (list[float]): A vector of cell type proportions summing to 1.0.
        fitness (float): The calculated fitness score based on MSE.
        mse (float): The raw Mean Squared Error of the prediction.
    """
    def __init__(self, num_cell_types):
        """
        Initializes a random individual with normalized genes.

        Args:
            num_cell_types (int): The number of cell types (genes length) to solve for.
        """
        #how many numbers (genes) this individual needs
        self.num_genes = num_cell_types

        #start with random numbers between 0.0 and 1.0
        #making a list of random floats
        self.genes = [random.random() for _ in range(num_cell_types)]
        
        #immediately fix them so they look like valid percentages (sum to 1)
        self.normalize()

        #placeholders for score variables
        self.fitness = 0.0
        self.mse = 0.0

    def normalize(self):
        """
        Enforces biological constraints on the gene vector.
        
        Ensures that:
        1. Non-negativity: All proportions are >= 0.
        2. Sum-to-one: The vector sums to exactly 1.0 (100%).
        """
        #repair function to force bio constraints
        #we need this because mutation might break the numbers
        
        #constraint 1: no negative numbers allowed in biology
        #loops through genes, if g is neg replace with 0.0, else keep g
        self.genes = [max(0.0, g) for g in self.genes]
        
        #constraint 2: sum must be exactly 1 (100%)
        #calc the total sum of the clean genes
        total = sum(self.genes)

        #check if total is valid to avoid division by zero error
        if total > 0:
            #divide by total to get percentage so they sum to 1
            self.genes = [g / total for g in self.genes]
        else:
            #edge case: if all genes became 0 (rare but possible via mutation)
            #we reset everyone to equal share to save the solution
            #for example if 4 types, everyone gets 0.25
            self.genes = [1.0 / self.num_genes for _ in self.genes]

#ga operators (evolution stuff)
def crossover(parent_1, parent_2, alpha=0.5):
    """
    Performs arithmetic crossover between two parents to produce a child.
    
    Implements the formula: Child = alpha * P1 + (1 - alpha) * P2.

    Args:
        parent_1 (Individual): The first parent.
        parent_2 (Individual): The second parent.
        alpha (float): The blending factor (default 0.5 for equal mix).

    Returns:
        Individual: A new child instance with combined genetic material.
    """
    #arithmetic crossover: mix two parents to make a child
    #create a new blank individual
    child = Individual(parent_1.num_genes)
    
    #loop through every gene slot and blend them
    for i in range(parent_1.num_genes):
        #mix formula: child = 0.5*mom + 0.5*dad
        child.genes[i] = (alpha * parent_1.genes[i]) + ((1 - alpha) * parent_2.genes[i])
    
    child.normalize() #mixing might break the sum=1 rule, so fix it
    return child

def mutate(individual, mutation_rate=0.05, step_size=0.05):
    """
    Applies creep mutation to an individual's genes.
    
    Randomly perturbs gene values by a fixed step size to maintain genetic diversity.

    Args:
        individual (Individual): The individual to mutate.
        mutation_rate (float): Probability of a single gene mutating.
        step_size (float): The magnitude of the mutation change (+/-).
    """
    #creep mutation: randomly nudge values up or down
    #loop through every gene in the person
    for i in range(individual.num_genes):
        
        #roll a dice to see if this gene mutates
        if random.random() < mutation_rate:
            
            #flip a coin: heads (50%) we go up, tails we go down
            if random.random() < 0.5:
                individual.genes[i] += step_size #increase
            else:
                individual.genes[i] -= step_size #decrease

            #safety check: dont let it go below 0
            if individual.genes[i] < 0:
                individual.genes[i] = 0.0

    individual.normalize() #re-balance the pie chart after changing values

def tournament_selection(population, k=4):
    """
    Selects a parent from the population using K-Way Tournament Selection.

    Args:
        population (list[Individual]): The current population pool.
        k (int): The tournament size (number of candidates).

    Returns:
        Individual: The individual with the highest fitness among the k randomly selected.
    """
    #we need to pick a parent, but we want good ones
    #pick k random folks from the crowd
    competitors = random.sample(population, k)
    
    #return the one with highest fitness score
    #this finds the "winner" of the tournament
    return max(competitors, key=lambda x: x.fitness)

#linear algebra & math
def predict_M(matrix_H, x_vec):
    """
    Computes the predicted expression vector using matrix multiplication.
    
    Mathematically performs: m_hat = H * x

    Args:
        matrix_H (list[list[float]]): The reference signature matrix (Genes x CellTypes).
        x_vec (list[float]): The estimated cell proportions vector.

    Returns:
        list[float]: The predicted bulk gene expression values.
    """
    
    #linear alg rule: matrix-vector multiplication (pred = H * x)
    #logic: multiply gene profiles (H) by cell props (x)
    
    g = len(matrix_H) #number of rows (genes)
    t = len(matrix_H[0]) #number of cols (celltypes)

    out = []
    #loop over each gene (row)
    for i in range(g):
        s = 0.0
        row = matrix_H[i]
        
        #calculate dot product for this row
        for j in range(t):
            #sum contribution of each cell type: amount * proportion
            s += row[j] * x_vec[j]
            
        #add the result for this gene to our list
        out.append(s)

    return out

def calculate_fitness(individual, matrix_H, target_M):
    """
    Evaluates the quality of a solution using Inverse Mean Squared Error (MSE).

    Args:
        individual (Individual): The candidate solution to evaluate.
        matrix_H (list[list[float]]): The reference matrix.
        target_M (list[float]): The observed (real) bulk expression data.

    Returns:
        float: The calculated fitness score (higher is better).
    """
    #generate prediction using current genes
    #ask: "if these were the proportions, what would the sample look like?"
    predicted = predict_M(matrix_H, individual.genes)

    #calc mean squared error (mse)
    #measures how different our prediction is from reality
    mse = 0.0
    
    #loop over every gene to compare
    for i in range(len(target_M)):
        #calculate the difference (residual)
        difference = target_M[i] - predicted[i]
        
        #square it to punish big errors (make them positive and huge)
        mse += difference * difference

    #divide by num genes to get avg error per gene
    mse = mse / len(target_M)

    #store the error in the object
    individual.mse = mse
    
    #calc fitness (invert mse)
    #we need a score where higher is better
    #small error -> high fitness. large error -> low fitness
    individual.fitness = 1.0 / (1.0 + mse)
    
    return individual.fitness

#main ga loop (for ONE sample)
def run_ga_one_sample(matrix_H, target_M, seed=123):
    """
    Executes the Genetic Algorithm for a single biological sample.

    Args:
        matrix_H (list[list[float]]): Reference matrix.
        target_M (list[float]): Target observed data vector.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple: Contains (best_genes, best_fitness, best_mse, fitness_history, mean_history, mse_history).
    """
    #set seed for reproducibility
    #ensures we get same random numbers every run
    random.seed(seed)

    #1. init population
    #figure out how many numbers we need per person
    num_cell_types = len(matrix_H[0])
    
    #make the list of random people
    pop = []
    for _ in range(POP_SIZE):
        pop.append(Individual(num_cell_types))

    #variables to track global best (hall of fame)
    #we keep this separately in case the population gets worse momentarily
    global_best_genes = None
    global_best_fitness = -1.0
    global_best_mse = float("inf")

    #history lists for plotting later
    best_fitness_history = []
    mean_fitness_history = []
    best_mse_history = []

    #loop generations (evolution cycles)
    for gen in range(GENERATIONS):
        
        #a evaluate everyone
        #calc fitness for every single person
        for ind in pop:
            calculate_fitness(ind, matrix_H, target_M)

        #sort: best fitness at top
        #lambda just tells it to look at .fitness
        pop.sort(key=lambda x: x.fitness, reverse=True)

        #record stats
        best_ind = pop[0] #taking the first one (best)
        
        #calc average fitness of everyone
        mean_fit = sum(ind.fitness for ind in pop) / len(pop)

        #save to history
        best_fitness_history.append(best_ind.fitness)
        mean_fitness_history.append(mean_fit)
        best_mse_history.append(best_ind.mse)

        #update hall of fame if new champ found
        if best_ind.fitness > global_best_fitness:
            global_best_fitness = best_ind.fitness
            global_best_mse = best_ind.mse
            global_best_genes = best_ind.genes[:] #[:] makes a copy so it doesnt change

        #create next gen
        new_pop = []

        #elitism: copy top guys unchanged
        #this guarantees we never lose our best solution
        for i in range(ELITISM_COUNT):
            clone = Individual(num_cell_types)
            clone.genes = pop[i].genes[:] #snapshot copy
            clone.normalize()
            clone.fitness = pop[i].fitness
            clone.mse = pop[i].mse
            new_pop.append(clone)

        #breeding: fill the rest of the slots
        
        while len(new_pop) < POP_SIZE:
            #select parents using tournament
            p1 = tournament_selection(pop, k=TOURNAMENT_K)
            p2 = tournament_selection(pop, k=TOURNAMENT_K)
            
            #create baby from parents
            child = crossover(p1, p2, alpha=ALPHA)
            
            #mutate child to add variety
            mutate(child, mutation_rate=MUTATION_RATE, step_size=STEP_SIZE)
            
            #add to new population
            new_pop.append(child)

        #replace old pop with the new one
        pop = new_pop

    #loop done, return the hall of fame winner and stats
    return global_best_genes, global_best_fitness, global_best_mse, best_fitness_history, mean_fitness_history, best_mse_history

#file helpers
def load_tsv_matrix(path):
    """
    Parses a TSV file into a data matrix.

    Args:
        path (str): File path to the TSV file.

    Returns:
        tuple: (list of gene names, list of column headers, matrix data as floats).
    """
    #basic tsv loader
    #open file with utf-8 encoding
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = list(reader)

    #split header and data
    header = rows[0]
    col_names = header[1:] #sample names

    genes = []
    data = []
    #loop through remaining rows
    for r in rows[1:]:
        genes.append(r[0]) #first col is gene name
        #convert the rest to floats
        data.append([float(x) for x in r[1:]])

    return genes, col_names, data

def align_by_genes(M_genes, M_data, H_genes, H_data):
    """
    Intersects and aligns two datasets by their common genes.
    
    Ensures that the rows of the observed matrix (M) and reference matrix (H)
    correspond to the exact same genes in the same order.

    Args:
        M_genes (list): Gene list from M.
        M_data (list): Data matrix from M.
        H_genes (list): Gene list from H.
        H_data (list): Data matrix from H.

    Returns:
        tuple: (common_genes, aligned_M_data, aligned_H_data)
    """
    #1. create dict for H genes (lookup map)
    #this makes finding genes super fast
    H_index = {}
    for index, gene_name in enumerate(H_genes):
        H_index[gene_name] = index

    #2. find genes present in both lists
    common = []
    for gene in M_genes:
        #check if gene exists in H dict
        if gene in H_index:
            common.append(gene)

    #crash if no match
    if len(common) == 0:
        raise ValueError("error: no common genes found between files!")

    #3. create map for M genes too
    M_index = {}
    for index, gene_name in enumerate(M_genes):
        M_index[gene_name] = index

    #4. rebuild data with only common genes, same order
    M_new = []
    H_new = []
    
    #loop through the common list
    for g in common:
        #find where this gene was in original lists
        old_m_idx = M_index[g]
        old_h_idx = H_index[g]
        
        #grab the rows and add to new lists
        M_new.append(M_data[old_m_idx])
        H_new.append(H_data[old_h_idx])

    return common, M_new, H_new

def safe_name(text):
    """
    Sanitizes a string for use as a valid filename.
    
    Replaces non-alphanumeric characters (except - and _) with underscores.

    Args:
        text (str): The raw string (e.g., sample name).

    Returns:
        str: The safe filename string.
    """
    #remove bad chars from filenames so computer doesnt crash
    out = []
    for ch in text:
        #check if letter, number, or safe symbol
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        else:
            out.append("_") #replace weird chars with underscore
    return "".join(out)

#plotting helpers
def plot_fitness(best_hist, mean_hist, out_png, title):
    """
    Generates and saves a convergence plot of the fitness history.

    Args:
        best_hist (list): History of best fitness scores.
        mean_hist (list): History of mean fitness scores.
        out_png (str): Path to save the PNG image.
        title (str): Title for the plot.
    """
    #create new figure
    plt.figure()
    #plot the two lines
    plt.plot(best_hist, label="best fitness")
    plt.plot(mean_hist, label="mean fitness")
    #labels
    plt.xlabel("generation")
    plt.ylabel("fitness (1 / (1+mse))")
    plt.title(title)
    plt.legend()
    #save to file
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close() #close memory

def save_history_tsv(out_tsv, best_hist, mean_hist, mse_hist):
    """
    Saves the evolutionary run statistics to a TSV file.

    Args:
        out_tsv (str): Output file path.
        best_hist (list): History of best fitness scores.
        mean_hist (list): History of mean fitness scores.
        mse_hist (list): History of MSE values.
    """
    #save the stats to a file
    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        #header
        w.writerow(["generation", "best_fitness", "mean_fitness", "best_mse"])
        #loop through generations and write rows
        for gen in range(len(best_hist)):
            w.writerow([gen, best_hist[gen], mean_hist[gen], mse_hist[gen]])

#master function (solve all)
def solve_all_samples():
    """
    Main driver function. Iterates through all samples in M.tsv, 
    performs deconvolution using GA, and saves results to best_X.tsv.
    """
    #make output folder if it doesnt exist
    os.makedirs(OUT_DIR, exist_ok=True)

    #load the data files
    M_genes, sample_names, M_data = load_tsv_matrix(M_PATH)
    H_genes, celltype_names, H_data = load_tsv_matrix(H_PATH)

    #align the matrices (make sure rows match)
    genes, M_data, H_data = align_by_genes(M_genes, M_data, H_genes, H_data)

    #store dimensions
    num_genes = len(genes)
    num_samples = len(sample_names)
    num_cell_types = len(celltype_names)

    print(f"config: genes={num_genes}, samples={num_samples}, celltypes={num_cell_types}")

    #prepare result matrix X (rows=celltypes, cols=samples)
    #init with zeros using loops
    X = []
    for _ in range(num_cell_types):
        #make a row of zeros
        row_of_zeros = [0.0] * num_samples
        X.append(row_of_zeros)

    #loop over each sample (patient)
    for j in range(num_samples):
        
        current_sample_name = sample_names[j]

        #extract target column for this sample
        target_M_vector = []
        for i in range(num_genes):
            target_M_vector.append(M_data[i][j])

        #unique seed for reproducibility
        #sample 0 uses 123, sample 1 uses 124, etc
        unique_seed = BASE_SEED + j
        
        #run genetic algorithm
        #this is the heavy lifting
        best_genes, best_fit, best_mse, best_hist, mean_hist, mse_hist = run_ga_one_sample(
            H_data, target_M_vector, seed=unique_seed
        )

        #store result in X matrix
        #put the best genes we found into the correct column
        for k in range(num_cell_types):
            X[k][j] = best_genes[k]

        print(f"sample {j+1}/{num_samples}: {current_sample_name} | mse={best_mse:.6f} | fit={best_fit:.4f}")

        #save plots and history?
        #check if we are allowed to plot
        should_plot = PLOT_EVERY_SAMPLE or (j < PLOT_LIMIT)
        if should_plot:
            clean_name = safe_name(current_sample_name)
            #make filenames
            png_filename = os.path.join(OUT_DIR, f"fitness_{j+1:03d}_{clean_name}.png")
            tsv_filename = os.path.join(OUT_DIR, f"history_{j+1:03d}_{clean_name}.tsv")
            
            #call helper functions
            plot_fitness(best_hist, mean_hist, png_filename, title=f"convergence: {current_sample_name}")
            save_history_tsv(tsv_filename, best_hist, mean_hist, mse_hist)

    #save final results
    print("saving final matrix...")
    with open(OUT_X_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")

        #header row (sample + cell type names)
        #note: this is transposed compared to how we store X
        writer.writerow(["sample"] + celltype_names)

        #data rows (one row per sample)
        for j in range(num_samples):
            #start with sample name
            row_data = [sample_names[j]]
            #append all cell type proportions for this sample formatted to 6 decimals
            for k in range(num_cell_types):
                row_data.append(f"{X[k][j]:.6f}") #X is stored as rows=celltypes, cols=samples
            #write to file
            writer.writerow(row_data)

    print(f"done! results saved to: {OUT_X_PATH}")

#standard check to run main
if __name__ == "__main__":
    solve_all_samples()