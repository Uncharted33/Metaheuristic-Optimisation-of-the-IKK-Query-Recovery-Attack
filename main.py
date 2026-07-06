import argparse
import random
import string
import traceback

#Config file containing system parameters such as the SMTP connection and debug settings
from config import Config, DebugMode
from ikk.optimizers import SimulatedAnnealing, DummyOptimizer, EvolutionaryStrategies, GeneticAlgorithm

# Allows user to input specific parameters per simulation
from ikk.params import Params

# The 5 different simulations, each corresponding to a Research Question (RQ)
from ikk.simulations.rq_1_coocsim import CoocSim  # RQ 1
from ikk.simulations.rq_2_paramsim import ParamSim  # RQ 2
from ikk.simulations.rq_3_deterministicikk import DeterministicIKK  # RQ 3
from ikk.simulations.rq_4_multipleruns import MultipleRuns  # RQ 4
from ikk.simulations.rq_5_querydist import QueryDistribution  # RQ 5

# Used to send an email containing all results
# Only used if send_result_email is True in config.py
from ikk.send_mail import SendMail

# Retrieves Public IP of machine for debugging purposes (parallelization)
from urllib.request import urlopen

# Import traceback for debugging purposes (sends error via mail/via command line)
import traceback

# Functions used throughout simulations
import re, random, string

# Function run allows a user to select one out of the 5 simulations and their respective parameters
def main():
    # The instance of one of the simulations (represented as a class, with a function run())
    instance = None

    # The name of the specific simulation, used to save results and decide on parameters
    simulation_name = None

    # A dictionary which will be filled with simulation specific parameters
    parameters = {}

    # STMP mail instance, which is used to send either debug mails or emails containing simulation results
    mail_instance = SendMail()

    # Debug instance, used to request system parameters
    config = Config()

    # If config.debug is True and the DebugMode is 'Mail' or the simulation sends a result email after its run
    # The system checks whether the SMTP connection works before it starts its run
    # Prints an error message if the SMTP connection cannot be set up and ends the run
    if (
        config.debug and config.debug_mode == DebugMode.Mail
    ) or config.send_result_email:
        if not mail_instance.test_connection():
            print("Failed to set up mail connection")
            return

    parser = argparse.ArgumentParser(
        description="Run the IKK query-recovery simulations with a chosen optimizer."
    )

    # test-run flag
    parser.add_argument(
        "--test-run",
        action="store_true",
        help="Run in test mode (uses smaller params).",
    )

    # simulation choice
    parser.add_argument(
        "--simulation", "-s",
        choices=["C", "P", "D", "M", "Q"],
        default="M",
        help=(
            "Which simulation to run:\n"
            "  C: co-occurrence similarity (RQ1)\n"
            "  P: parameter similarity (RQ2)\n"
            "  D: deterministic IKK (RQ3)\n"
            "  M: multiple runs (RQ4)\n"
            "  Q: query distribution (RQ5)"
        ),
    )

    # optimizer choice
    parser.add_argument(
        "--optimizer", "-o",
        choices=["sa", "es", "ga", "dummy"],
        default="ga",
        help="Which optimizer to use: sa, es, ga or dummy.",
    )

    # number of runs/simulations
    parser.add_argument(
        "--num-runs", "-n",
        type = int,
        default = 1,
        help = "How many protocol runs to simulate (overrides Params default)"
    )

    # SA hyperparameters
    parser.add_argument("--init-temperature", type=float, default=1.0,
                        help="(SA) initial temperature")
    parser.add_argument("--cooling-rate",    type=float, default=0.999,
                        help="(SA) cooling rate")
    parser.add_argument("--reject-threshold", type=int,   default=50000,
                        help="(SA) reject threshold")

    # ES hyperparameters
    parser.add_argument("--mu",     type=int,   default=10,
                        help="(ES) number of parents μ")
    parser.add_argument("--lam",    type=int,   default=100,
                        help="(ES) population size λ")
    parser.add_argument("--k", type=int, default=None,
                        help="(ES) Tournament size")
    parser.add_argument("--plus", action="store_true",
                        help="(ES) Strategy")

    # GA hyperparameters
    parser.add_argument("--pop_size",     type=int,   default=100,
                        help="(GA) Population Size")
    parser.add_argument("--elite_size",    type=float,   default=0.2,
                        help="(GA) Best parents to keep every generation")
    parser.add_argument("--gens",   type=int,   default=500,
                        help="(GA) Number of generations")
    parser.add_argument("--c_rate",   type=float,  default=0.4,
                        help="(GA) Crossover rate")
    parser.add_argument("--m_rate",      type=float, default=0.2,
                        help="(GA) Mutation rate")
    parser.add_argument("--p_trunc",      type=float, default=0.2,
                        help="(GA) Parent selection truncation")

    parser.add_argument(
        "--c_type", "-ct",
        type = str,
        choices=["oop", "rop", "otp", "msk", "apx"],
        default="apx",
        help = "Type of crossover applied in GA"
    )

    args = parser.parse_args()

    # 2) Map simulation choice to class & name
    SIM_MAP = {
        "C": ("RQ1-CoocSim", CoocSim),
        "P": ("RQ2-ParamSim", ParamSim),
        "D": ("RQ3-DeterministicIKK", DeterministicIKK),
        "M": ("RQ4-MultipleRuns", MultipleRuns),
        "Q": ("RQ5-QueryDist", QueryDistribution),
    }
    sim_key = args.simulation.upper()
    simulation_name, SimClass = SIM_MAP[sim_key]

    # 3) Build optimizer
    OPT_MAP = {
        "sa": (
            SimulatedAnnealing,
            {
                "init_temperature": args.init_temperature,
                "cooling_rate": args.cooling_rate,
                "reject_threshold": args.reject_threshold,
            },
        ),
        "es": (
            EvolutionaryStrategies,
            {
                "mu": args.mu,
                "lam": args.lam,
                "gens": args.gens,
                "m_rate": args.m_rate,
                "k": args.k,
                "plus": args.plus,
            },
        ),
        "ga": (
            GeneticAlgorithm,
            {
                "pop_size": args.pop_size,
                "gens": args.gens,
                "elite_size": args.elite_size,
                "p_trunc": args.p_trunc,
                "c_rate": args.c_rate,
                "m_rate": args.m_rate,
                "c_type": args.c_type,
            },
        ),
        "dummy": (DummyOptimizer, {}),
    }
    OptClass, opt_kwargs = OPT_MAP[args.optimizer]
    optimizer = OptClass(**opt_kwargs)

    # 4) Instantiate and run
    instance = SimClass(optimizer)
    # Asks the user, on the command line, if it prefers a test run ('Y') or prefers a normal run ('N')
    # Each Simulation class has a test version and a normal version
    # The test version has certain parameters set very low, so test will not take to long 
    # Useful for debug purposes
    # test_sim = False
    # while True:
    #     try:
    #         choice = str(input("Test run? [Y/N]: ")).lower()
    #         if choice == "y":
    #             test_sim = True
    #             break
    #         elif choice == "n":
    #             break
    #     except Exception as e:
    #         print("The value you entered is not correct. Please try again!")
    #
    # # Asks the user, on the command line, to select the simulation it wants to run
    # # Depending on the user choice it sets the global simulation instance to a specific simulation class
    # # Input C corresponds to RQ1 regarding the correlation between co-occurrence similarity and results obtained
    # # Input P corresponds to RQ2 regarding the correlation between the input parameters of the Simulated Annealing algorithm
    # # Input D corresponds to RQ3 researching the effect of the proposed deterministic IKK attack
    # #   (which takes in account overall word occurrence in a given dataset)
    # # Input M corresponds to RQ4 researching the effect of combining multiple protocol runs to boost the obtained results
    # # Input R corresponds to RQ5 researching the effect of using different distributions to simulate queries
    # while True:
    #     try:
    #         question = "Simulation?\n"
    #         question += "\t1) C(o-occurrence similarity)\n"
    #         question += "\t2) P(arameter similarity)\n"
    #         question += "\t3) D(eterministic IKK)\n"
    #         question += "\t4) M(ultiple runs)\n"
    #         question += "\t5) Q(uery dist)\n"
    #         question += "[C/P/D/M/Q]: "
    #         choice = str(input(question)).lower()
    #         if choice == "c":
    #             simulation_name = "RQ1-CoocSim"
    #             break
    #         elif choice == "p":
    #             simulation_name = "RQ2-ParamSim"
    #             break
    #         elif choice == "d":
    #             simulation_name = "RQ3-DeterministicIKK"
    #             break
    #         elif choice == "m":
    #             simulation_name = "RQ4-MultipleRuns"
    #             break
    #         elif choice == "q":
    #             simulation_name = "RQ5-QueryDist"
    #             break
    #     except Exception as e:
    #         ip = str(get_pub_ip())
    #         sender = SendMail()
    #         sender.send_error(simulation_name, traceback.format_exc(), ip)
    #
    # # Map optimizer keys to (class, hyperparam-spec)
    # # hyperparam-spec is a list of tuples: (arg-name, type, default)
    # OPTIMIZERS = {
    #     "sa": (
    #         SimulatedAnnealing,
    #         [
    #             ("init_temperature", float, 1.0),
    #             ("cooling_rate", float, 0.999),
    #             ("reject_threshold", int, 50000),
    #         ]
    #     ),
    #     "es": (
    #         EvolutionaryStrategies,
    #         [
    #             ("mu", int, 25),
    #             ("lam", int, 100),
    #             ("generations", int, 1000),
    #         ]
    #     ),
    #     "dummy": (
    #         DummyOptimizer,
    #         []  # no hyperparameters
    #     ),
    #     # later you can add:
    #     # "ga": (GeneticAlgorithm, [("pop_size", int, 50), ...]),
    #     # "tabu": (TabuSearch, [("tabu_size", int, 100), ("max_iters", int,1000)]),
    # }
    #
    # # === 4) Which optimizer? ===
    # opt_name = None
    # while opt_name not in OPTIMIZERS:
    #     choice = input("Select optimizer [sa/es/dummy]: ").strip().lower()
    #     if choice in OPTIMIZERS:
    #         opt_name = choice
    #     else:
    #         print("Invalid choice; please enter 'sa'/'es'/'dummy'.")
    #
    # # === 5) Prompt for hyperparameters of that optimizer ===
    # opt_class, hp_spec = OPTIMIZERS[opt_name]
    #
    # hp_values = {}
    # for name, typ, default in hp_spec:
    #     while True:
    #         inp = input(f"{name} [{default}]: ").strip()
    #         if not inp:
    #             hp_values[name] = default
    #             break
    #         try:
    #             hp_values[name] = typ(inp)
    #             break
    #         except ValueError:
    #             print(f"⚠️  Please enter a valid {typ.__name__} for {name}.")
    #
    # # === 6) Build optimizer and inject into IKK ===
    # optimizer = opt_class(**hp_values)
    # instance = MultipleRuns(optimizer)

    # Generates an id of a run (combination of the simulation name and a random set of 9 ASCII letters and digits
    id = str(simulation_name) + "-default-" + str(args.optimizer) + "-popsize-" + str(random_id())

    # Retrieves the public IP of the machine the simulation is run on
    # Can be useful if multiple (public) machines are used to calculate simulations
    # Is set to 0.0.0.0 if the debugging mode is 'print' so that the test can be run easily without internet connection
    # ip = str(get_pub_ip())
    if config.debug_mode == DebugMode.Print:
        ip = "0.0.0.0"

    # Requests the user to input parameters based on the selected simulation
    parameters["num_runs"] = args.num_runs

    # Runs a simulation based on whether it was a test run or not
    try:
        if args.test_run:
            print("TEST RUN")
            instance.test_run(parameters, simulation_name, id, ip)
        else:
            print("NORMAL RUN")
            instance.run(parameters, simulation_name, id, ip)
    except Exception as e:
        sender = SendMail()
        sender.send_error(simulation_name, traceback.format_exc(), ip)

    # After the user observes 'TEST RUN' or 'NORMAL RUN' and config.debug == False and config.send_result_mail == True
    #   it can decide to uncouple the Python process from any terminal on a remote machine:
    # This ensures the process will not be killed after closing the terminal
    # This can be done on Linux (remote) machines using:
    # 'CTRL+Z' pauses the current process in the background
    # 'disown -h %X' uncouples background process X from the current opened terminal (X = 1 usually)
    # 'bg' puts the last process in the background


# Retrieves the current (public) ip of the machine running a simulation
def get_pub_ip():
    data = str(urlopen("http://checkip.dyndns.com/").read())
    return re.compile(r"Address: (\d+\.\d+\.\d+\.\d+)").search(data).group(1)


# Generates a random id of the form 'XXX-XXX-XXX' where X is an ASCII letter or a digit
def random_id():
    result = ""
    for i in range(0, 3):
        result += random.choice(string.ascii_letters + string.digits)
    result += "-"
    for i in range(0, 3):
        result += random.choice(string.ascii_letters + string.digits)
    result += "-"
    for i in range(0, 3):
        result += random.choice(string.ascii_letters + string.digits)
    return result


main()
