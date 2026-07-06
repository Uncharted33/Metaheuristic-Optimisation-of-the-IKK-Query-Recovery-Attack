# File: ikk/optimizers.py
import random
import copy
import math
import numpy as np
from abc import ABC, abstractmethod
import itertools

class Optimizer(ABC):
    """
    Base class for all IKK search strategies.
    Split into two phases so each algorithm can decide
    how to build its own initial state.
    """

    @abstractmethod
    def generate_init_state(self,
                            variables: list,
                            domain:    list,
                            known_assignments:         dict,
                            sk_cooc:        np.ndarray,
                            bk_cooc:        np.ndarray
                            ) -> any:
        """
        Build the algorithm-specific “initial state”.

        Args:
            variables: list of query‐ids
            domain:    list of keyword‐ids
            Mp:        background co‐occurrence matrix
            Mc:        observed co‐occurrence matrix

        Returns:
            init_state: whatever your algorithm uses to start (e.g. a mapping dict, a population list, a candidate object…)
            :param known_assignments:
        """
        pass

    @abstractmethod
    def optimize(self,
                 init_state: any,
                 domain:     list,
                 sk_cooc:         np.ndarray,
                 bk_cooc:         np.ndarray
                 ) -> (dict, dict):
        """
        Run your search from the given initial state.

        Args:
            init_state: output of generate_init_state()
            variables:  list of query‐ids
            domain:     list of keyword‐ids
            Mp:         background co‐occurrence matrix
            Mc:         observed co‐occurrence matrix

        Returns:
            mapping: dict mapping each variable→domain item
            stats:   dict of run statistics (cost, iterations, etc.)
        """
        pass


class SimulatedAnnealing(Optimizer):
    """
    SA packs both phases:
      - generate_init_state(): random one‐to‐one mapping
      - optimize(): the annealing loop
    """

    def __init__(self, init_temperature=1.0, cooling_rate=0.999, reject_threshold=50000):
        self.init_temperature = init_temperature
        self.cooling_rate     = cooling_rate
        self.reject_threshold = reject_threshold

    def generate_init_state(self, variable_list, domain_list, known_assignments, sk_cooc, bk_cooc):
        init_state = {}
        val_list = domain_list.copy()

        for i, var in enumerate(variable_list):
            value = random.choice(val_list)
            init_state[var] = value
            val_list.remove(value)

        init_state.update(known_assignments)

        return init_state

    def optimize(self, init_state, domain_list, sk_cooc, bk_cooc):
        # The current_state variable of the ANNEAL method contains a mapping for every query in the system to a unique keyword
        # Every loop in the while loop changed this state by 1 or 2 mappings if the total Euclidean distance in terms of cooccurrence counts is
        #   better than the state before
        current_state = init_state.copy()
        stats = {}

        # Only in the case of the deterministic IKK setting, splits queries assigned a None value and queries assigned a not None value
        none_assigned_queries = []
        # if query_in_range_dict is not None and keyword_in_range_dict is not None:
        #     none_assigned_queries, current_state = self.remove_None_queries(
        #         current_state
        #     )

        # The reversed_current_state variable was added by us for efficiency sake (as we can easily find values and change them)
        # Adding a reversed_current_state variable and changing 1 or 2 values is far more efficient than
        #   generating the reversed current state every iteration in the while loop
        reversed_current_state = dict((v, k) for k, v in current_state.items())

        # The current_temperature variable contains the current temperature of the (Simulated) Annealing algorithm (it is initialized to
        #   the init_temperature value chosen by the user while starting the simulation
        current_temperature = self.init_temperature
        cooling_rate = self.cooling_rate
        reject_threshold = self.reject_threshold

        stats["init_temperature"] = current_temperature
        stats["cooling_rate"] = cooling_rate
        stats["reject_threshold"] = reject_threshold

        # sequential_rejects is a variable used by the Simulated Annealing algorithm to ensure the system will stop sooner if it does not find
        #   a better state (mapping between queries and keywords) for a long time
        # In most of our simulations the Simulated Annealing algorithm stops if the while loop does not find a better state 50000 times
        sequential_rejects = 0

        # The following variables are used for logging interesting information regarding the Simulated Annealing algorithm, in short:
        # - total_count logs the amount of loops the Simulated Annealing algorithm takes before returning, either because the current temperature approaches
        #   zero or the maximum rejection rate is met
        # - accepted_count logs the amount of loops where a new state was accepted
        total_count = 0
        accepted_count = 0

        # The following variables are used for logging interesting information regarding the Simulated Annealing algorithm, in short:
        # - E_min is the lowest (squared) Euclidean distance between the two matrices the system encounters
        #   (initialized at the highest possible (squared) Euclidean distance between two matrices (dimensions * 1))
        # - E_max is the highest (squared) Euclidean distance between the two matrices the system encounters
        #   (initialized at the lowest possible (squared Euclidean distance between two matrics (0))
        # - E_total_loops is the total (squared) Euclidean distance between the two matrices in every loop combined
        # - E_accepted_loops is the total (squared) Euclidean distance between the two matrices combined for every loops where a new state was accepted
        E_min = len(sk_cooc.index.tolist()) ** 2
        E_max = 0
        E_total_loops = 0
        E_accepted_loops = 0
        score_improvement_generations = []

        current_cost = self.find_squared_Euclidean_distance(
            current_state,
            sk_cooc,
            bk_cooc,
        )

        # The while loop below should stop if the current temperature reaches 0 (or if another condition is met)
        # The current temperature however is calculated by taking a percentage of the initial temperature every iteration of the while loops and
        #   both the initial temperature and this 'cool down rate' are expressed in floats
        # If have the number which is one number above 0.0, which is expressable in floats in Python,
        #   and you take for example 0.9 of it this number is closer to that number than to 0.0 and is thus rounded to the first number
        # Therefore the system stops at the approx_zero variable which is closest to 0.0 as we can get
        approx_zero = 2.465e-321

        # The system runs until the current temperature reaches approximately zero (fixed amount of loops, depending on the input parameters
        #   init_temperature and cool_down_rate) or a new state has not bee accepted for {{ reject_rate }} iterations of the while loop
        while (
                current_temperature > approx_zero and sequential_rejects < reject_threshold
        ):

            # Chooses next candidate state by changing one or two mappings as opposed to the current state
            # changed_query_2 can be None
            (
                next_state,
                reversed_next_state,
                changed_query_1,
                changed_query_2,
            ) = self.choose_new_state(
                current_state,
                reversed_current_state,
                domain_list,
            )

            # Calculates cost change of changing a mapping between the current state of the system and the (candidate) next state
            cost_change_old, cost_change_new = self.calculate_cost_change(
                current_state,
                next_state,
                sk_cooc,
                bk_cooc,
                changed_query_1,
                changed_query_2,
            )
            next_cost = current_cost - cost_change_old + cost_change_new
            E = next_cost - current_cost

            # Checks if the next state should be accepted as it is better than the current state
            accept_new_state = self.accept_new_state(E, current_temperature)

            # If the next state is accepted as it has a lower (squared) Euclidean distance than:
            # - The next state is set as the current state for the next iteration of the while loop, the reversed_current_state variable is
            #   set accordingly as well
            # - The amount of sequential_rejects (current amount of consecutive iterations of the while loop where no new state has been accepted) is set to 0
            # - The current cost is set to the (squared) Euclidean distance of the mappings in the next state
            # - The logging variables are updated accordingly
            if accept_new_state:
                current_state = next_state.copy()
                reversed_current_state = reversed_next_state.copy()

                sequential_rejects = 0

                # Because of rounding errors the next cost might become a bit lower than 0 (and stay that way as the optimal solution is met)
                #   (only in the case where the server knowledge is an exact subset of the background knowledge). This if loop ensures this stays that way
                if next_cost < 0:
                    assert (
                            cost_change_new == 0.0
                    )  # Meaning we found the exact right mapping
                    next_cost = 0.0

                current_cost = next_cost

                # The following part of the code adds interesting information of this iteration to their corresponding variables
                accepted_count += 1
                E_accepted_loops += E

            # If the next (candidate) state is not accepted the sequential_rejects variable is incremented by one
            else:
                sequential_rejects += 1

            # The following part of the code adds interesting information of this iteration to their corresponding variables
            total_count += 1

            E_total_loops += E
            if E < E_min:
                E_min = E
            if E > E_max:
                E_max = E

            # The current_temperature is decreased using the cooling_rate
            current_temperature = cooling_rate * current_temperature

        # Merges queries that were split in None assigned queries and other queries at the end of the deterministic IKK protocol run
        # if (
        #         query_in_range_dict is not None
        #         and keyword_in_range_dict is not None
        #         and len(none_assigned_queries) > 0
        # ):
        #     current_state = self.merge_queries(none_assigned_queries, current_state)

        guess_of_E = {
            "E_max": E_max,
            "E_min": E_min,
            "E_avg_all": E_total_loops / total_count,
            "E_avg_accept": E_accepted_loops / accepted_count,
        }

        stats["current_temperature"] = current_temperature
        stats["sequential_rejects"] = sequential_rejects
        stats.update(guess_of_E)
        stats["total_count"] = total_count
        stats["accepted_count"] = accepted_count

        return current_state, stats

    # Method remove_None_queries is used to remove None assigned queries in case of the deterministic IKK attack
    # These None assigned queries are regarded not assignable in our designed protocol
    def remove_None_queries(self, current_state):
        temp_current_state = current_state.copy()
        none_assigned_queries = []
        for query, keyword in current_state.items():
            if keyword is None:
                none_assigned_queries.append(query)
                temp_current_state.pop(query)
        return none_assigned_queries, temp_current_state

    # Method find_squared_Euclidean_distance was added as it is more efficient than the methodology as proposed by Islam et al. in their paper
    # To calculate whether a new state should be accepted, Islam et al. compare the total squared Euclidean distance of new mapping (new state) to
    #   the total squared Euclidean distance of the old state
    # To calculate these mappings Islam et al. calculate the squared Euclidean distance between the server_knowledge_cooccurrence_matrix and a subset of
    #   the background_knowledge_cooccurrence_matrix every iteration of
    # the while loop at a total complexity of O(n*2) where n denotes the amount of queries in the system.
    # As only 1 or 2 mappings are changed in the (simplified) version of the IKK attack we figured it would make more sense to compute
    #   the current cost once and then changing only the costs of the changed mappings
    # at a cost of at most O(2n)/O(n). This dramatically changes the runtime of the attack in this Python script.
    # Method find_squared_Euclidean_distance therefore calculates the squared Euclidean distance between two matrices once
    #   (with only a subset of the background_knowledge_cooccurrence_matrix considered)
    def find_squared_Euclidean_distance(
        self,
        current_state,
        server_knowledge_cooccurrence_matrix,
        background_knowledge_coocurrence_matrix,
    ):

        # The rows and columns of the server_knowledge_cooccurrence_matrix/the queries
        rows = list(server_knowledge_cooccurrence_matrix.index.tolist())
        columns = rows

        current_cost = 0
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                k = current_state.get(row)
                l = current_state.get(column)

                # Queries which have been assigned None in the deterministic IKK setting
                # This should never occur in the original IKK setting
                if k is not None and l is not None:
                    current_cost += (
                        server_knowledge_cooccurrence_matrix.loc[row, column]
                        - background_knowledge_coocurrence_matrix.loc[k, l]
                    ) ** 2

        return current_cost

    # Method choose_new_state is used to choose a new candidate state for the Simulated Annealing algorithm. This can be done in two ways:
    # - IKK method:
    #   1) Randomly select a query, keyword (q_1:k_1 for simplicity sake) mapping (in the current state) to change
    #   2) Choose another keyword (k_2 for example) from the domain list (all keywords in the system) and assign this keyword to
    #     the query chosen in step 1 (q_1)
    #   3) The mapping (q_1:k_1) changes to (q_1:k_2) in the next state
    #   4) Check whether k_2 is already assigned to another query (q_2)
    #       If that is not the case:
    #           5) Return the next state
    #       If that is the case:
    #           5) Change mapping (q_2:k_2) to (q_2:k_1) in the next state
    #           6) Return the next state
    # - deterministic IKK method:
    #   In this method the total occurrences of queries/keywords are taken into regard (i.e. how many documents each query/keywords occurs in
    #     at least once, relative to the total amount of documents in a dataset)
    #   The selection of a new query/keyword is not completely random, but only taken from a subset of the queries/keywords that are within the right range
    #     (based on the Hoeffding Inequality as used by Cash et al. in their paper)
    def choose_new_state(
        self,
        current_state,
        reversed_current_state,
        domain_list,
        query_in_range_dict=None,
        keyword_in_range_dict=None,
    ):
        next_state = current_state.copy()
        reversed_next_state = reversed_current_state.copy()

        random_query, random_keyword = random.choice(list(next_state.items()))

        in_range_domain_list = domain_list

        if query_in_range_dict is not None:
            in_range_domain_list = query_in_range_dict[random_query]

        # Asserts the new_random_keyword variable is never the same as the random_keyword variable
        in_range_domain_list = [
            keyword for keyword in in_range_domain_list if keyword != random_keyword
        ]

        # In the unlikely case that there are no values in range for this query (without assigning the current mapped keyword)
        # The system returns the current state as the next state. As the Euclidean distance is the same, this means the 'next state' is rejected
        if len(in_range_domain_list) != 0:
            new_random_keyword = random.choice(in_range_domain_list)
        else:
            return current_state, reversed_current_state, random_query, None

        # Only in the deterministic IKK setting
        if query_in_range_dict is not None:
            count = 0
            # The while loop is used to find a 'new_random_keyword' to assign to the query and simulate a new state, by:
            #   1) Picking a keyword that was not mapped to a query already (reversed_current_state.get(new_random_keyword) is None
            #   2) Finding a keyword that was mapped to another query, but is in the right range
            while (
                reversed_current_state.get(new_random_keyword) is not None
                and not reversed_current_state.get(new_random_keyword)
                in keyword_in_range_dict[random_keyword]
            ):
                count += 1
                new_random_keyword = random.choice(in_range_domain_list)

                # If we tried twice as much possibilities as there are possible matches for a keyword we return the current state without
                #   changing a state.
                # As the next state and the current state have the same Euclidean distance the next state is rejected
                if count == 2 * len(keyword_in_range_dict[random_keyword]):
                    return current_state, reversed_current_state, random_query, None

        next_state[random_query] = new_random_keyword
        reversed_next_state[new_random_keyword] = random_query

        new_random_query = reversed_current_state.get(new_random_keyword)

        if new_random_query is None:
            reversed_next_state.pop(random_keyword)
            return next_state, reversed_next_state, random_query, None
        elif new_random_query is not None:
            next_state[new_random_query] = random_keyword
            reversed_next_state[random_keyword] = new_random_query
            return next_state, reversed_next_state, random_query, new_random_query

    # Method calculate cost change calculates the changes in (squared) Euclidean distance due to (a) changed mapping(s) between
    #   current state and next state
    # The complexity is O(2n) at most (if two mappings were changed) and O(n) if only one mapping was changed as opposed to the O(n^2) algorithm as
    #   described by Islam et al.
    def calculate_cost_change(
        self,
        current_state,
        next_state,
        server_knowledge_cooccurrence_matrix,
        background_knowledge_coocurrence_matrix,
        query_1,
        query_2,
    ):
        cost_change_old = 0
        cost_change_new = 0

        row = query_1
        k = current_state.get(row)
        k_prime = next_state.get(row)
        mappings_changed = {row: {"k": k, "k_prime": k_prime}}
        row_2 = query_2
        if row_2 is not None:
            k_2 = current_state.get(row_2)
            k_prime_2 = next_state.get(row_2)
            mappings_changed[row_2] = {"k": k_2, "k_prime": k_prime_2}

        for i, column in enumerate(list(current_state.keys())):
            l = current_state.get(column)
            l_prime = next_state.get(column)
            for row_identifier, corresponding_values in mappings_changed.items():
                server_knowledge_cell_value = server_knowledge_cooccurrence_matrix.loc[
                    row_identifier, column
                ]
                cost_change_old += (
                    server_knowledge_cell_value
                    - background_knowledge_coocurrence_matrix.loc[
                        corresponding_values["k"], l
                    ]
                ) ** 2
                cost_change_new += (
                    server_knowledge_cell_value
                    - background_knowledge_coocurrence_matrix.loc[
                        corresponding_values["k_prime"], l_prime
                    ]
                ) ** 2

        cost_change_old = (
            cost_change_old * 2
        )  # Column values and row values as the matrices are symmetric
        cost_change_new = cost_change_new * 2

        for row_identifier, corresponding_values in mappings_changed.items():
            for row_identifier_2, corresponding_values_2 in mappings_changed.items():
                cost_change_old -= (
                    server_knowledge_cooccurrence_matrix.loc[
                        row_identifier, row_identifier_2
                    ]
                    - background_knowledge_coocurrence_matrix.loc[
                        corresponding_values["k"], corresponding_values_2["k"]
                    ]
                ) ** 2
                cost_change_new -= (
                    server_knowledge_cooccurrence_matrix.loc[
                        row_identifier, row_identifier_2
                    ]
                    - background_knowledge_coocurrence_matrix.loc[
                        corresponding_values["k_prime"],
                        corresponding_values_2["k_prime"],
                    ]
                ) ** 2
        return cost_change_old, cost_change_new

    # Method accept_new_state determines whether a new state should be accepted or not
    # A next state is accepted if:
    # - The value of E is lower than 0, meaning that the (squared) Euclidean distance of the next state is lower than current state and therefore better
    # - With a (very) small probability exp(-E / current_temperature) is accepted (meaning that if we randomly pick a value between 0 and 1 and
    #   it is lower than the exp the next state is accepted
    def accept_new_state(self, E, current_temperature):
        accept_new_state = False
        if E < 0:
            accept_new_state = True
        else:
            # RuntimeWarnings are defined as errors instead of warnings (so we can catch them)
            e = random.random()

            # Unfortunately it is sometimes the case that -E / current_temperature is lower than Python can express causing a RuntimeWarning
            # To catch this adequately (as this means the exponent nears -inf and is thus lower than e) we catch this using a try, except block
            try:
                if e < np.exp(-E / current_temperature):
                    accept_new_state = True
            except RuntimeWarning as e:
                pass
        return accept_new_state

    # Method merge_queries merges the queries that were assigned None and all other queries in current_state
    def merge_queries(self, none_assigned_queries, current_state):
        result = current_state.copy()
        for query in none_assigned_queries:
            result[query] = None
        return result

class EvolutionaryStrategies(Optimizer):
    def __init__(self, mu=10, lam=100, gens=7500, m_rate=0.2, k=None, plus = True):
        self.mu = mu # nr of parents
        self.lam = lam # nr of children
        self.gens = gens # nr of generations allowed
        self.m_rate = m_rate # adaptive mutation rate
        self.k = k # nr of tournament participants
        self.plus = plus # es strategy

    def generate_init_state(self, variable_list, domain_list, known_assignments, sk_cooc, bk_cooc):
        nr_queries = len(variable_list)
        nr_keywords = len(domain_list)
        return [np.random.choice(nr_keywords, nr_queries, replace=False) for i in range(self.mu)]

    def fitness(self, ind, S_arr, Bk_arr):
        ind = np.asarray(ind, dtype=int)
        B_sub = Bk_arr[np.ix_(ind, ind)]
        return np.linalg.norm(S_arr - B_sub)

    def mutation(self, ind, domain_list):
        nr_queries = len(ind)
        nr_keywords = len(domain_list)

        if random.random() < self.m_rate:
            i, j = random.sample(range(nr_queries), 2)
            ind[i], ind[j] = ind[j], ind[i]
        else:
            used = set(ind)
            choices = list(set(range(nr_keywords)) - used)
            if choices:
                i = random.sample(range(nr_queries), 1)
                ind[i] = random.choice(choices)

        return ind

    def selection(self, pop, fitnesses):
        if self.k is not None:
            selected_pop = []
            selected_fitness = []

            for i in range(self.mu):
                idx = random.sample(range(len(pop)), self.k)
                tournament_pop = [pop[i] for i in idx]
                tournament_fit = [fitnesses[i] for i in idx]

                selected_idx = int(np.argmin(tournament_fit))
                selected_pop.append(tournament_pop[selected_idx])
                selected_fitness.append(tournament_fit[selected_idx])
        else:
            idx = np.argsort(fitnesses)[:self.mu]
            selected_pop = [pop[i] for i in idx]
            selected_fitness = [fitnesses[i] for i in idx]

        return selected_pop, selected_fitness

    def local_search(self, ind, S_arr, Bk_arr):
        best = ind.copy()
        best_fitness = self.fitness(best, S_arr, Bk_arr)

        for i in range(len(best)):
            for j in range(i+1, len(best)):
                temp = best.copy()
                temp[i], temp[j] = temp[j], temp[i]
                score = self.fitness(temp, S_arr, Bk_arr)
                if score < best_fitness:
                    best = temp
                    best_fitness = score
        return best

    def get_assignments_mapping(self, best_ind, sk_cooc, bk_cooc):
        queries = list(sk_cooc.index)
        keywords = list(bk_cooc.index)

        return {queries[i]: keywords[best_ind[i]] for i in range(len(queries))}

    def cheap_diversity_metric(self, pop, best_ind):
        d = np.count_nonzero(pop != best_ind, axis=1)
        mean = float(d.mean())
        return mean/len(best_ind)

    def diversity_metric(self, pop, num_pairs=500):
        if isinstance(pop, list):
            pop = np.stack(pop, axis=0)

        rng = np.random.default_rng()
        total_pairs = len(pop) * (len(pop) - 1) // 2
        s = min(num_pairs, total_pairs)

        i = rng.integers(0, len(pop) - 1, size=s)
        j = i + 1 + rng.integers(0, len(pop) - 1 - i, size=s)

        d = np.count_nonzero(pop[i] != pop[j], axis=1)
        mean = float(d.mean())

        return mean/len(pop[0])

    def optimize(self, init_pop, domain_list, sk_cooc, bk_cooc):
        PARAMS = {
            'MU': self.mu,
            'LAM': self.lam,
            'GENS': self.gens,
            'MUTATION_RATE': self.m_rate,
            'K': self.k,
            'PLUS': self.plus,
        }
        # Work with numpy instead of df because it's faster
        S_arr = sk_cooc.values
        B_arr = bk_cooc.values

        # First population and fitnesses
        pop = init_pop.copy()
        pop_fitness = [self.fitness(ind, S_arr, B_arr) for ind in pop]

        # Initialize the best_ind and best_fit which will be returned in the end
        best_idx = int(np.argmin(pop_fitness))
        best_ind, best_fit = pop[best_idx].copy(), pop_fitness[best_idx]

        # Dictionary to log useful optimization run data besides set-up
        stats = {
            'distances': [],
            'diversity': [],
            'global_diversity': [],
            'gen_of_best': 0,
            'stagnation_count': [],
            'experimental_info': PARAMS.copy()
        }
        last_improvement_gen = 0

        for gen in range(self.gens):
            offspring = []

            if gen == 0:
                pool, fitness = pop, pop_fitness
            else:
                pool, fitness = self.selection(pop, pop_fitness)

            stats['diversity'].append(self.cheap_diversity_metric(pool, best_ind))
            if gen % 50 == 0:
                stats['global_diversity'].append(self.diversity_metric(pool))

            for _ in range(self.lam):
                parent = random.choice(pool)
                child = self.mutation(parent.copy(), domain_list)
                offspring.append(child)

            offspring_fitnesses = [self.fitness(ind, S_arr, B_arr) for ind in offspring]

            if self.plus:
                next_pop = pool + offspring
                next_fitnesses = fitness + offspring_fitnesses

                next_pop = np.array(next_pop, dtype=object)
                next_fitnesses = np.array(next_fitnesses)

                pop_best_index = int(np.argmin(next_fitnesses))
                pop_best_ind, pop_best_fit = next_pop[pop_best_index], next_fitnesses[pop_best_index]
            else:
                next_pop = np.array(offspring, dtype=object)
                next_fitnesses = np.array(offspring_fitnesses)

                pop_best_index = int(np.argmin(next_fitnesses))
                pop_best_ind, pop_best_fit = next_pop[pop_best_index], next_fitnesses[pop_best_index]

            # sorted_indices = np.argsort(fitnesses)
            # selected = [next_pop[i] for i in sorted_indices[:self.mu]]
            # parent_fitnesses = [fitnesses[i] for i in sorted_indices[:self.mu]]

            if pop_best_fit < best_fit:
                best_fit = pop_best_fit
                best_ind = pop_best_ind
                stats['stagnation_count'].append(gen - last_improvement_gen)
                last_improvement_gen = gen

            # Update best
            stats['distances'].append(best_fit)

            # next population
            pop = next_pop
            pop_fitness = next_fitnesses

        # # Retrieve query->keyword assignment from the best permutation
        # best_index = np.argmin(parent_fitnesses)
        # best_ind = pop[best_index]

        mapping = self.get_assignments_mapping(best_ind, sk_cooc, bk_cooc)
        stats['best_distance'] = best_fit
        stats['gen_of_best'] = last_improvement_gen

        return mapping, stats

class GeneticAlgorithm(Optimizer):
    def __init__(self, pop_size=100, gens=7500, elite_size=0.2, p_trunc=0.2, c_rate=0.4, m_rate=0.2, c_type="apx"):
        self.pop_size = pop_size
        self.gens = gens
        self.elite_size = elite_size
        self.p_trunc = p_trunc
        self.c_rate = c_rate
        self.m_rate = m_rate
        self.c_type = c_type

    def generate_init_state(self, variable_list, domain_list, known_assignments, sk_cooc, bk_cooc):
        nr_queries = len(variable_list)
        nr_keywords = len(domain_list)
        return [np.random.choice(nr_keywords, nr_queries, replace=False) for i in range(self.pop_size)]

    def fitness(self, ind, S_arr, Bk_arr):
        B_sub = Bk_arr[np.ix_(ind, ind)]
        return np.linalg.norm(S_arr - B_sub)

    def maskcx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            child = np.full(nr_queries, -1, dtype=int)
            mask = np.random.rand(nr_queries) < 0.5
            child[mask] = pop1[mask]
            fill = [g for g in pop2 if g not in child[mask]]
            child[~mask] = fill[:np.sum(~mask)]
            return child
        return pop1.copy()

    def ocx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            cut = np.random.randint(nr_queries)
            child = np.empty(nr_queries, dtype=int)
            child[:cut] = pop1[:cut]

            used = set(child[:cut].tolist())
            fill = [g for g in pop2 if g not in used]
            child[cut:] = fill[:nr_queries - cut]
            return child
        return pop1.copy()

    def pmcx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            cut = np.random.randint(nr_queries)
            child = np.empty(nr_queries, dtype=int)
            child[:cut] = pop1[:cut]
            child[cut:] = pop2[cut:]

            used = set(child[:cut].tolist())
            mate = {pop2[i] : pop1[i] for i in range(cut, nr_queries)}

            for i in range(cut, nr_queries):
                v = child[i]
                while v in used and v in mate:
                    v = mate[v]
                child[i] = v
                used.add(v)

            return child
        return pop1.copy()

    def apx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            child = np.full(nr_queries, -1, dtype=int)

            agree_mask = (pop1 == pop2)
            child[agree_mask] = pop1[agree_mask]

            used = set(child[agree_mask].tolist())
            empty_pos = [i for i in range(nr_queries) if child[i] == -1]

            pool = list(((set(pop1.tolist()) | set(pop2.tolist())) - used))
            random.shuffle(pool)
            pool_idx = 0

            fallback = 0
            empty = len(empty_pos)

            for i in empty_pos:
                a, b = pop1[i], pop2[i]

                if a not in used and b not in used:
                    v = a if random.random() < 0.5 else b
                    child[i] = v
                    used.add(v)
                elif a not in used:
                    child[i] = a
                    used.add(a)
                elif b not in used:
                    child[i] = b
                    used.add(b)
                else:
                    while pool_idx < len(pool) and pool[pool_idx] in used:
                        pool_idx += 1
                    child[i] = pool[pool_idx]
                    used.add(pool[pool_idx])
                    pool_idx += 1
                    fallback += 1

            return child, fallback,  empty
        return pop1.copy(), 0, 0

    def twoocx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            c1, c2 = sorted(np.random.choice(np.arange(nr_queries), size=2, replace=False))
            child = np.full(nr_queries, -1, dtype=int)

            child[c1:c2] = pop1[c1:c2]
            used = set(child[c1:c2].tolist())
            fill = [g for g in pop2 if g not in used]

            for k in range(nr_queries - c2 + c1):
                child[(c2 + k) % nr_queries] = fill[k]

            return child
        return pop1.copy()

    def twopmcx(self, pop1, pop2):
        nr_queries = len(pop1)
        if random.random() < self.c_rate:
            c1, c2 = sorted(np.random.choice(np.arange(nr_queries), size=2, replace=False))
            child = np.full(nr_queries, -1, dtype=int)

            child[c1:c2] = pop1[c1:c2]
            used = set(child[c1:c2].tolist())

            outside = list(range(0, c1)) + list(range(c2, nr_queries))
            for i in outside:
                v = pop2[i]
                if v not in used:
                    child[i] = v
                    used.add(v)

            holes = [i for i in outside if child[i] == -1]
            fill = [g for g in pop2 if g not in used]

            for i in holes:
                child[i] = fill.pop()

            return child
        return pop1.copy()

    def mutation(self, ind, domain_list):
        nr_queries = len(ind)
        nr_keywords = len(domain_list)

        if random.random() < self.m_rate:
            i, j = random.sample(range(nr_queries), 2)
            ind[i], ind[j] = ind[j], ind[i]
        else:
            used = set(ind)
            choices = list(set(range(nr_keywords)) - used)
            if choices:
                i = random.sample(range(nr_queries), 1)
                ind[i] = random.choice(choices)

        return ind

    def local_search(self, ind, S_arr, Bk_arr):
        best = ind.copy()
        best_fitness = self.fitness(best, S_arr, Bk_arr)

        for i in range(len(best)):
            for j in range(i+1, len(best)):
                temp = best.copy()
                temp[i], temp[j] = temp[j], temp[i]
                score = self.fitness(temp, S_arr, Bk_arr)
                if score < best_fitness:
                    best = temp
                    best_fitness = score
        return best

    def get_assignments_mapping(self, best_ind, sk_cooc, bk_cooc):
        queries = list(sk_cooc.index)
        keywords = list(bk_cooc.index)

        return {queries[i]: keywords[best_ind[i]] for i in range(len(queries))}

    def cheap_diversity_metric(self, pop, best_ind):
        d = np.count_nonzero(pop != best_ind, axis=1)
        mean = float(d.mean())
        return mean/len(best_ind)

    def diversity_metric(self, pop, num_pairs=500):
        if isinstance(pop, list):
            pop = np.stack(pop, axis=0)

        rng = np.random.default_rng()
        total_pairs = len(pop) * (len(pop) - 1) // 2
        s = min(num_pairs, total_pairs)

        i = rng.integers(0, len(pop) - 1, size=s)
        j = i + 1 + rng.integers(0, len(pop) - 1 - i, size=s)

        d = np.count_nonzero(pop[i] != pop[j], axis=1)
        mean = float(d.mean())

        return mean/len(pop[0])

    def optimize(self, init_pop, domain_list, sk_cooc, bk_cooc):
        # Optimization settings
        PARAMS = {
            'POP_SIZE': self.pop_size,
            'NUM_GEN': self.gens,
            'ELITE_SIZE': self.elite_size,
            'P_TRUNC': self.p_trunc,
            'CROSSOVER_RATE': self.c_rate,
            'MUTATION_RATE': self.m_rate,
            'C_TYPE': self.c_type
        }
        # Work with numpy instead of df because it's faster
        S_arr = sk_cooc.values
        B_arr = bk_cooc.values

        # First population and fitnesses
        pop = init_pop.copy()
        pop_fitness = [self.fitness(ind, S_arr, B_arr) for ind in pop]

        # Initialize the best_ind and best_fit which will be returned in the end
        best_idx = int(np.argmin(pop_fitness))
        best_ind, best_fit = pop[best_idx].copy(), pop_fitness[best_idx]

        # Dictionary to log useful optimization run data besides set-up
        stats = {
            'distances': [],
            'diversity': [],
            'global_diversity': [],
            'gen_of_best': 0,
            'stagnation_count': [],
            'experimental_info': PARAMS.copy()
        }
        last_improvement_gen = 0

        fallback_rates = []

        elite_count = int(round(self.pop_size * self.elite_size))
        elite_count = max(0, min(elite_count, self.pop_size))

        parent_pool_count = int(round(self.pop_size * self.p_trunc))
        parent_pool_count = max(1, min(parent_pool_count, self.pop_size))

        offspring_count = self.pop_size - elite_count

        for gen in range(self.gens):
            fb_sum = 0
            empty_sum = 0

            idx = np.argsort(pop_fitness)
            pop = [pop[i] for i in idx]
            pop_fitness = [pop_fitness[i] for i in idx]

            elites = [ind.copy() for ind in pop[:elite_count]]
            elites_fitness = pop_fitness[:elite_count]

            pool = pop[:parent_pool_count]

            stats['diversity'].append(self.cheap_diversity_metric(pool, best_ind))
            if gen % 50 == 0:
                stats['global_diversity'].append(self.diversity_metric(pool))

            offsprings = []

            for _ in range(offspring_count):
                # Select parents
                p1 = random.choice(pool)
                p2 = random.choice(pool)

                # Generate child through crossover and mutation
                if self.c_type == 'oop':
                    child = self.ocx(p1, p2)
                elif self.c_type == 'rop':
                    child = self.pmcx(p1, p2)
                elif self.c_type == 'msk':
                    child = self.maskcx(p1, p2)
                elif self.c_type == 'apx':
                    child,fb,empty = self.apx(p1, p2)
                    fb_sum += fb
                    empty_sum += empty
                else:
                    child = self.twoocx(p1, p2)

                child = self.mutation(child, domain_list)
                offsprings.append(child)

            rate = (fb_sum / empty_sum) if empty_sum > 0 else 0
            fallback_rates.append(rate)

            offsprings_fitness = [self.fitness(ind, S_arr, B_arr) for ind in offsprings]

            pop = elites + offsprings
            pop_fitness = elites_fitness + offsprings_fitness

            pop_best_index = int(np.argmin(pop_fitness))
            pop_best_ind, pop_best_fit = pop[pop_best_index], pop_fitness[pop_best_index]

            if pop_best_fit < best_fit:
                best_fit = pop_best_fit
                best_ind = pop_best_ind
                stats['stagnation_count'].append(gen - last_improvement_gen)
                last_improvement_gen = gen

            # Update best
            stats['distances'].append(best_fit)

        # # Retrieve query->keyword assignment from the best permutation
        # best_index = np.argmin(parent_fitnesses)
        # best_ind = pop[best_index]
        stats['fallback_rates'] = fallback_rates
        mapping = self.get_assignments_mapping(best_ind, sk_cooc, bk_cooc)
        stats['best_distance'] = best_fit
        stats['gen_of_best'] = last_improvement_gen

        return mapping, stats

class DummyOptimizer(Optimizer):
    """
    No-op: same phases but trivial.
    """

    def generate_init_state(self, variables, domain, Mp, Mc):
        # just do a random mapping
        pool = domain.copy()
        random.shuffle(pool)
        return {v: pool[i] for i,v in enumerate(variables)}

    def optimize(self, init_state, variables, domain, Mp, Mc):
        return init_state, {"note": "dummy optimizer"}
