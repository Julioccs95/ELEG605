import random
import toy_conj, vocab, model
import matplotlib.pyplot as plt #To make distribution graphs
import numpy as np
import networkx as nx
import random, torch

import time

def timed(tag, fn, *args, **kwargs):
    #Start the timer
    t0 = time.perf_counter()
    #Calculates time to run the function
    out = fn(*args, **kwargs)
    print(f"[TIME] {tag}: {time.perf_counter() - t0:.2f}s")
    return out



# ---------------------------------------------------------------------------
# FORMAL RUN SETTINGS
# ---------------------------------------------------------------------------
RUN_TAG       = "formal"

ROUNDS  = 7
SEEDS   = 800      
KEEP    = 75     
STEPS   = 750      # was 1500;

N_EIG      = 10    #NUmber of eigenvalues to use for the Diversity aware 
K_CLUSTERS = 10    #Number of clusters

SEED_SOURCE  = "random"  # "empty" | "random" 
SEARCH_MODE  = "two_flip"  # "one_flip" | "two_flip"
SELECT_MODE  = "diverse" # "diverse" | "plain"

TEMP_MODE  =   "early_hot" # "fixed" | "early_hot" |
TEMP_FIXED = 1.3
TEMP_A     = 0.8
TEMP_B     = 0.3
EARLY      = 5

PAIR_SAMPLES = 1200    #Samples used for the two flip to sample into doing the change in bitstring

RANDOM_SEEDS = [42]   
 




def local_search_all(seeds):
     #Runs the local search for the bitstrings given and returns the improved graphs
    return [toy_conj.greedy_search_from_startpoint(
        #pair_samples is the number of random two-edge-flip pairs the local search tries at each stalled step before it declares a local optimum.
                None, s, mode=SEARCH_MODE, pair_samples=PAIR_SAMPLES)[0]
            for s in seeds]

   
    
def safe_hist(values, bins=30, **kwargs):
    values = np.asarray(values)
    if values.size == 0:
        return
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-9:                 # all values identical
        lo, hi = lo - 0.5, hi + 0.5
    plt.hist(values, bins=min(bins, max(1, int(hi - lo) + 1)),
             range=(lo, hi), **kwargs)


#CHANGED: remove duplicates up to graph isomorphism, not just identical strings.
#The same star has many different bitstrings (one per relabelling), which flooded the db.
def canon(s):
    G = nx.from_numpy_array(toy_conj.bitstring_to_adj(s))
    #Conducts a hashing function that makes it to avoid isomorphic graphs
    return nx.weisfeiler_lehman_graph_hash(G)



def dedup_top(strings, k):
    #Gets the top k unique set of strings
    seen, out = set(), []
    for s in sorted(set(strings), key=toy_conj.reward_calc, reverse=True):
        h = canon(s)
        if h not in seen:
            seen.add(h)
            out.append(s)
        if len(out) == k:
            break
    return out


#
def random_bits():
    return "".join(random.choice("01") for _ in range(toy_conj.M))


# ---------------------------------------------------------------------------
#CHANGED: Diversify & Conquer selection (steps 1-2 of the plan, defined once)
# ---------------------------------------------------------------------------
_score_cache = {}
def score(s):
    # reward_calc is called many times per round, so cache(temporary storage location) it
    if s not in _score_cache:
        _score_cache[s] = toy_conj.reward_calc(s)
    return _score_cache[s]


def feature(s):
    """Step 1: isomorphism-invariant vector = top-N_EIG adjacency eigenvalues + edge density."""
    A = np.asarray(toy_conj.bitstring_to_adj(s), dtype=float)
    n = A.shape[0]
    eig = np.sort(np.linalg.eigvalsh(A))[::-1]      # eigenvalues only (relabelling-invariant)
    top = np.zeros(N_EIG)
    top[:min(N_EIG, n)] = eig[:N_EIG]               # pad with zeros if n < N_EIG, but get the eigenvalues sett
    #Density is the indicator to how full the graph is or the fraction of all possible edges that are actually present
    density = A.sum() / (n * (n - 1)) if n > 1 else 0.0
    return np.append(top, density)


def kmeans(X, k, iters=100, seed=0):
    #X denotes the data matrix ; k, number of clusters ; iter, as number of iterations
    """Plain NumPy k-means with k-means++ init. Returns a cluster label per row."""
    rng = np.random.default_rng(seed)
    #Seed from random generation
    n = len(X)
    k = min(k, n)
    #Pick a randpom point as a center sample from 0-n
    centers = [X[rng.integers(n)]]
    #For the numbers from 0 to n
    for _ in range(1, k):
        #Calculate the squared distance to each of the centers
        #Gets the cluster with the closes distance
        #-1 means the last dimension
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        #If the sum of distances is 0, then it picks a random cluster
        if d2.sum() == 0:
            
            centers.append(X[rng.integers(n)])
        else:
            #Use the distances to make into a probability 
            centers.append(X[rng.choice(n, p=d2 / d2.sum())])
    #Convert the centers into a numpy array 
    C = np.array(centers)

    #Convert the labels into n -1 list
    labels = np.full(n, -1)
    for _ in range(iters):
        #Repeat the k-means iteration
        #Compute the distances
        dist = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        #Assignt to the smallest distance
        new = dist.argmin(1)
        #If nothing has changed by checking new and labels, then stop, meaning they converge
        if np.array_equal(new, labels):
            break
        #Otherwise save the new labels                                
        labels = new
        #Loop into each cluster
        for j in range(k):
            #Get the members of each cluster
            members = X[labels == j]
            #If the cluster is not 0
            if len(members):
                #Calculate the mean
                C[j] = members.mean(0)
            else:                                   # empty cluster: re-seed on farthest point
                #Get the nearest-center distance, then get the largest out of all of them and denote them as the new center index
                C[j] = X[dist.min(1).argmax()]
    return labels


def diverse_select(cands, keep, k):
    """Step 2: replaces the score-only db line. Returns bitstrings sorted best-first."""
    pool = sorted(set(cands))                       # step 4: exact-string dedup
    if len(pool) <= keep:
        print(f"  [diverse_select] pool {len(pool)} <= KEEP {keep}: no selection happening")
        return sorted(pool, key=score, reverse=True)

    X = np.array([feature(s) for s in pool])        # step 5: one feature vector per candidate per each column
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)         # standardise the density 
    labels = kmeans(X, k)                           # step 6: k-means, nothing deleted labels

    clusters = {}
    for s, lab in zip(pool, labels):
        clusters.setdefault(lab, []).append(s)
        #Define each string into each cluster
    for lab in clusters:                            # step 7: best score first inside each cluster
        clusters[lab].sort(key=score, reverse=True)

    # visit clusters by their best member, so the global best is always picked first
    order = sorted(clusters, key=lambda l: score(clusters[l][0]), reverse=True)

    picked, idx = [], {l: 0 for l in order}         # step 8: round-robin until KEEP
    while len(picked) < keep:
        progressed = False
        #Visit the cluster in each order
        for l in order:
            #If there is any other candidates left, then pick the next candidate
            if idx[l] < len(clusters[l]):
                picked.append(clusters[l][idx[l]])
                idx[l] += 1
                progressed = True
                if len(picked) == keep:
                    break
                #Checks if the loop has progressed and keep number has been reached
        if not progressed:
            break

    #Sorts the largest to smallest cluster values
    sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    #Diagnostic to see cluster suzes, selected amount and sizes etc
    print(f"  [diverse_select] pool {len(pool)} -> {len(picked)} | "
          f"{len(clusters)} clusters, sizes {sizes[:8]}...")

    # keep everything the diagnostics need
    _last_sel.update(pool=pool, X=X, labels=labels, clusters=clusters,
                     picked=picked, keep=keep, k=k)
    #returns the picked ordered graphs
    return sorted(picked, key=score, reverse=True)  # step 9: db[0] is still the best graph


# ---------------------------------------------------------------------------
#CHANGED: diagnostics for the diversity-aware selection
# ---------------------------------------------------------------------------
_last_sel = {}


def check_feature_invariance(s, trials=5):
    """CHECK 0: relabelling a graph must not change its feature vector."""
    #If feature invariance, thent relabeling does not change the feature values
    A = np.asarray(toy_conj.bitstring_to_adj(s), dtype=float)
    n = A.shape[0]
    f0 = feature(s)
    worst = 0.0
    for _ in range(trials):
        #Test trials number of permutation
        #Relable the vertices
        p = np.random.permutation(n)
        #Apply the different labels into the graph
        Ap = A[p][:, p]
        #Calculate the eigenvalues
        eig = np.sort(np.linalg.eigvalsh(Ap))[::-1]
        top = np.zeros(N_EIG)
        top[:min(N_EIG, n)] = eig[:N_EIG]
        fp = np.append(top, Ap.sum() / (n * (n - 1)))
        worst = max(worst, np.abs(fp - f0).max())
        #Check if they are all symmetric by checkiung the transpose, and the matrix and diagonal entries
    sym = np.allclose(A, A.T) and np.all(np.diag(A) == 0)
    print(f"[CHECK 0] adjacency symmetric, no self-loops: {sym} | "
          f"max feature change under relabelling: {worst:.2e} "
          f"({'OK' if worst < 1e-8 else 'NOT INVARIANT'})")


def diagnose(tag, prev_db=None):
    """Prints checks 1-5 for the most recent diverse_select call."""
    if not _last_sel:
        print(f"[{tag}] no clustering happened (pool <= KEEP), nothing to check")
        return
    pool, X, labels = _last_sel["pool"], _last_sel["X"], _last_sel["labels"]
    #Clustering labels, picked cluster values
    clusters, picked = _last_sel["clusters"], _last_sel["picked"]
    #Number of kept graphs and the number of clusters k 
    keep, k = _last_sel["keep"], _last_sel["k"]
    #Picked set
    picked_set = set(picked)
    print(f"\n========== DIVERSITY DIAGNOSTICS: {tag} ==========")

    # CHECK 1: k-means itself
    #calculate the centers for each cluster
    C = np.array([X[labels == l].mean(0) for l in sorted(clusters)])
    #Calculates the inertia, or in other words the distance average to the cluster center
    inertia = sum(((X[labels == l] - C[i]) ** 2).sum()
                  for i, l in enumerate(sorted(clusters)))
    #Gets the sizes of each cluster
    sizes = [len(clusters[l]) for l in sorted(clusters)]
    print(f"[CHECK 1] k-means: requested k={k}, non-empty clusters={len(clusters)}, "
          f"inertia={inertia:.1f}")
    print(f"          cluster sizes min/median/max = {min(sizes)}/"
          f"{int(np.median(sizes))}/{max(sizes)} "
          #How many clusters contain exactly one graph
          f"| singletons={sum(s == 1 for s in sizes)} "
          #Percentage of how much largest cluster holds
          f"| largest cluster holds {max(sizes) / len(pool):.0%} of pool")

    # per-cluster profile: what shape each cluster is, and how many were picked
    print("          cluster | size | picked | best score | mean edges | top eigenvalue")
    #sorts the cluster by score
    for l in sorted(clusters, key=lambda l: score(clusters[l][0]), reverse=True):
        #Each member
        mem = clusters[l]
        #Calculates the average number of edges, divide by 2 since we have double edges since it's symmetric graphs
        edges = np.mean([np.asarray(toy_conj.bitstring_to_adj(s)).sum() / 2 for s in mem])
        #Calculates the average number of eigenvalues in each cluster
        lam1 = np.mean([feature(s)[0] for s in mem])
        #number of graphs picked in the picked_set
        n_pick = sum(s in picked_set for s in mem)
        print(f"          {l:7d} | {len(mem):4d} | {n_pick:6d} | {score(mem[0]):10.4f} "
              f"| {edges:10.1f} | {lam1:14.3f}")

    # CHECK 2: round-robin balance
    #Gets the total number that have been picked from each cluster
    picks = [sum(s in picked_set for s in clusters[l]) for l in clusters]
    #this is the number of picks per cluster
    quota = keep / len(clusters)
    #Checks for the cluster number that is under the quota
    short = [l for l in clusters if len(clusters[l]) < quota]
    #all() is true if all the items is true 
    #Essentially, we check if all the clusters smaller than the quota is or has been all selected?
    capped_ok = all(p == len(clusters[l]) for l, p in zip(clusters, picks)
                    if len(clusters[l]) < quota)
    print(f"[CHECK 2] round-robin: fair share ~{quota:.0f} per cluster | "
          f"picked per cluster min/max = {min(picks)}/{max(picks)} | "
          f"{len(short)} small clusters fully taken: {capped_ok}")
    # within each cluster the picked items must be the top-scoring ones
    #Checks if for every cluster set(clsuter) <= , which is a set inequality to check if the top p were actually checked
    order_ok = all(set(clusters[l][:p]) <= picked_set for l, p in zip(clusters, picks))
    print(f"          within-cluster picks are the top-scoring members: {order_ok}")

    # CHECK 3: unique shapes (WL hash = isomorphism classes)
    baseline = sorted(pool, key=score, reverse=True)[:keep]   # old score-only selection
    #Checks for the unique shapes
    #Shapes contains the unique hash lengths
    shapes = lambda ss: len({canon(s) for s in ss})
    #Counts the number of unique graphs in the pool used in the diveristy aware
    print(f"[CHECK 3] unique shapes (WL hash): pool={shapes(pool)} | "
          #get the length of unique in the shapes picked and the unique from the kept baseline selection
          f"diverse pick={shapes(picked)} | score-only top-{keep}={shapes(baseline)}")
    lab_of = dict(zip(pool, labels))
    #Print to show the unique labels or cluster labels covered 
    print(f"          clusters covered: diverse={len({lab_of[s] for s in picked})} | "
          #Conducts the same for the baseline selection
          f"score-only={len({lab_of[s] for s in baseline})} of {len(clusters)}")

    # CHECK 4: quality is kept checked like in the original paper
    ps = [score(s) for s in picked]
    bs = [score(s) for s in baseline]
    #The max in picked is the same as in the general pool
    print(f"[CHECK 4] best score kept: {max(ps) == max(score(s) for s in pool)} | "
          f"mean diverse={np.mean(ps):.4f} vs score-only={np.mean(bs):.4f} | "
          f"overlap with score-only: {len(picked_set & set(baseline))}/{keep}")
    spread = lambda ss: np.mean(np.linalg.norm(
        X[[pool.index(s) for s in ss]] - X[[pool.index(s) for s in ss]].mean(0), axis=1))
    #Calculate and show the mean distance from the centroid
    print(f"          feature spread (mean dist to centroid): diverse={spread(picked):.3f} "
          f"vs score-only={spread(baseline):.3f}  (diverse should be larger)")

    # CHECK 5: iterative refinement (selection is re-run each round on the new pool)
    if prev_db is not None:
        new = len(picked_set - set(prev_db))
        print(f"[CHECK 5] iterative refinement: {new}/{len(picked)} of db are new this round")
    print("=" * 52 + "\n")


def temperature_schedule(max_len):
    """Fixed float for the vanilla arm; a per-position list for the positional arms."""
    if TEMP_MODE == "fixed":
        return TEMP_FIXED
    early, late = (TEMP_A, TEMP_B) if TEMP_MODE == "early_hot" else (TEMP_B, TEMP_A)
    #Here we set a potion of the early to have a different temperature than the second half
    return [early] * min(EARLY, max_len) + [late] * max(0, max_len - EARLY)


# round 0: random seeds -> local search -> keep the best
# round 0 seed source: "empty" | "random" | "tree" | "mixed"
SEED_SOURCE = "empty"

if SEED_SOURCE == "empty":
    graphs = [toy_conj.empty_starting_point() for _ in range(SEEDS)]
elif SEED_SOURCE == "random":
    graphs = [toy_conj.random_graph_bits() for _ in range(SEEDS)]
elif SEED_SOURCE == "tree":
    graphs = ([toy_conj.random_double_star() for _ in range(SEEDS)])
else:  # mixed
    graphs = ([toy_conj.random_graph_bits() for _ in range(SEEDS // 2)]
              + [toy_conj.random_tree_bits() for _ in range(SEEDS // 2)])

#CHANGED: initial database is also cluster-balanced

# round 0
t0 = time.perf_counter()
#Conduct local search on all the initial seeded graphs
searched = local_search_all(graphs)
print(f"[TIME] round 0 local_search: {time.perf_counter() - t0:.1f}s "
      f"({len(graphs)} restarts)")

#Construct the initial database 
db = (diverse_select(searched, KEEP, K_CLUSTERS) if SELECT_MODE == "diverse"
      else sorted(set(searched), key=score, reverse=True)[:KEEP])

check_feature_invariance(db[0])
diagnose("round 0")


#Train the tokenizer
vocab.train_tokenizer(db, n_tokens=100)   # once, never retrain

#max len of the encoded graph
max_len = max(len(vocab.encode(s)) for s in db)



m = model.build_model(vocab.vocab_size(), max_len)   # build the model
#Keep track of the weight change
w0 = m.lm_head.weight.detach().clone()

#Adaptive temperature implementation
TEMP = temperature_schedule(max_len)
print(f"[TEMP] mode={TEMP_MODE} | schedule="
      f"{TEMP if isinstance(TEMP, float) else f'{TEMP[0]}x{min(EARLY, max_len)} + {TEMP[-1]}x{max(0, max_len - EARLY)}'}")

#Initial list of encoded strings in the databasse 
seqs0 = [vocab.encode(s) for s in db]

print(f"[ENC] chars {len(db[0])} | tokens {len(vocab.encode(db[0]))} "
      f"| ids {vocab.encode(db[0])} | back {len(vocab.decode(vocab.encode(db[0])))}")

with torch.no_grad():
    losses = model.per_position_loss(m, seqs0, max_len)

print(f"[LOSS] per-position mean loss: {np.round(losses, 3)}")


#baseline scores of random graphs, to compare against raw transformer samples
rand_scores = [toy_conj.reward_calc(random_bits()) for _ in range(SEEDS)]

for r in range(1, ROUNDS + 1):
    t_round = time.perf_counter()

    #train on db, sample, filter invalid, local search
    #Start by encoding the strings via the tokenizer
    seqs = [vocab.encode(s) for s in db]

    t0 = time.perf_counter()
    model.train(m, seqs, max_len, steps=STEPS)
    t_train = time.perf_counter() - t0

    w1 = m.lm_head.weight.detach()
    #Weight change between the current round and previous round
    print(f"round {r}: weight change = {(w1 - w0).abs().mean().item():.6f}")
    w0 = w1.clone()

    t0 = time.perf_counter()
    #Decode the sample of the generated graphs
    sampled = [vocab.decode(x) for x in model.sample(m, SEEDS, max_len, temperature=TEMP)]
    t_sample = time.perf_counter() - t0

    #Output to see if the model is running well
    print(f"[VALID] M={toy_conj.M} | first sample len {len(sampled[0])} "
        f"| valid={toy_conj.is_valid(sampled[0])} | starts {sampled[0][:60]}")


    # positional check: does the schedule actually reach the sampler?
    bits = np.array([[int(c) for c in s[:max_len]] for s in sampled if len(s) >= max_len])
    if len(bits):
        e = min(EARLY, bits.shape[1])
        print(f"[TEMPDIAG] round {r}: bit rate early {bits[:, :e].mean():.3f} "
              f"| late {bits[:, e:].mean():.3f} "
              f"| uniq raw {len(set(sampled))}")

    #drop invalid samples instead of letting local search turn them into the empty graph
    n_valid = sum(toy_conj.is_valid(s) for s in sampled)
    valid = [s for s in sampled if toy_conj.is_valid(s)]

    t0 = time.perf_counter()
    #Conduct the local search onh the generated graphs
    improved = local_search_all(valid)                     
    t_search = time.perf_counter() - t0

    prev_db = db
    _last_sel.clear()

    #selection, toggled by SELECT_MODE
    t0 = time.perf_counter()
    searched = db + improved
    db = (diverse_select(searched, KEEP, K_CLUSTERS) if SELECT_MODE == "diverse"
          else sorted(set(searched), key=score, reverse=True)[:KEEP])
    #Add to the db the improved graphs but then sort and then choose the best scoring graphs
    t_select = time.perf_counter() - t0

    print(f"[TIME] round {r}: train {t_train:.1f}s | sample {t_sample:.1f}s "
          f"| search {t_search:.1f}s | select {t_select:.1f}s "
          f"| total {time.perf_counter() - t_round:.1f}s")

    if SELECT_MODE == "diverse":
        diagnose(f"round {r}", prev_db)

    print("BESTGRAPH", db[0])

    #Print the bets scores and the scores that were chosen in the round
    scores = [score(s) for s in db]
    best_score = max(scores)

    # --- quick check: what do the best graphs look like from several positions? ---
    seen = {0, min(10, len(db) - 1), len(db) - 1}
    for j in sorted(seen):
        G = nx.from_numpy_array(toy_conj.bitstring_to_adj(db[j]))
        degs = sorted((d for _, d in G.degree()), reverse=True)
        print(f"round {r}: db[{j}] of {len(db)} degrees {degs[:5]} ... "
              f"| max {degs[0]} | edges {G.number_of_edges()}")

        # ---draw the same graphs
        pos = nx.spring_layout(G, seed=0)
        plt.figure(figsize=(6, 6))
        nx.draw_networkx(G, pos=pos, node_size=120, width=1.0,
                         with_labels=False, node_color="cornflowerblue")
        plt.title(f"round {r} — db[{j}] | score {score(db[j]):.4f} "
                  f"| edges {G.number_of_edges()} | max deg {degs[0]}")
        plt.axis("off")
        plt.savefig(f"bestgraph_round_{r}_db{j}.png", dpi=150)
        plt.close()


    #Plot 1: the kept db
    plt.figure(figsize=(8,5))
    safe_hist(scores, bins=30, edgecolor="black")

    plt.axvline(best_score, color="red", linestyle="--", label=f"Best = {best_score:.4f}")
    plt.title(f"Score Distribution - Round {r}")
    plt.xlabel("Reward Score")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"score_distribution_round_{r}.png")
    plt.close()

    #Plot 2: raw transformer samples (before local search) vs random graphs.
    #Disconnected graphs (score <= -1000) are left out so the histogram stays readable.
    raw = [score(s) for s in valid]
    raw_c = [x for x in raw if x > -1000]
    rand_c = [x for x in rand_scores if x > -1000]
    plt.figure(figsize=(8,5))
    if rand_c:
        safe_hist(rand_c, bins=30, alpha=0.5, label=f"random (connected {len(rand_c)})")
        
    if raw_c:
        safe_hist(raw_c,  bins=30, alpha=0.5, label=f"transformer (connected {len(raw_c)})")
    plt.title(f"Raw samples vs random - Round {r}")
    plt.xlabel("Reward Score")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"raw_vs_random_round_{r}.png")
    plt.close()

    #Distribution  statistics
    raw_mean = np.mean(raw_c) if raw_c else float("nan")
    raw_sd = np.std(raw_c, ddof=1) if len(raw_c) > 1 else float("nan")
    print(f"round {r}: best {best_score:.4f} "
          f"| mean {sum(scores) / len(scores):.4f} "
          f"| raw sample mean (connected) {raw_mean:.4f} "
          f"| raw sample std (connected) {raw_sd:.4f} "
          f"| valid samples {n_valid}/{len(sampled)} "
          f"| mean len {np.mean([len(s) for s in sampled]):.1f} "
          f"| raw uniq {len(set(sampled))} "
          f"| counterexamples {sum(toy_conj.is_counterexample(s) for s in db)}")

    print(f"round {r}: temp={TEMP_MODE} | select={SELECT_MODE} | "
        f"pool {len(searched)} | pool shapes {len({canon(s) for s in searched})} "
        f"| db shapes {len({canon(s) for s in db})} "
        f"| best {best_score:.4f} | db mean {np.mean(scores):.4f}")


    #save counterexamples here (reward_calc no longer writes files)
    with open(toy_conj.COUNTEREXAMPLE_FILE, "a") as f:
        for s in db:
            if toy_conj.is_counterexample(s):
                f.write(f"{r}\t{score(s)}\t{s}\n")
