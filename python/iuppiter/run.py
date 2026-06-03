import argparse

import iuppiter

# python3 python/iuppiter/run.py 2ala examples/2ala.prmtop examples/2ala.rst7 6000 0 10 1

# Create the parser
parser = argparse.ArgumentParser(description="Process PDB code and seed.")

# Add the arguments
parser.add_argument("name", type=str, help="Name of the simulation.")
parser.add_argument("prmtop", type=str, help="Relative path to the .prmtop file.")
parser.add_argument("inpcrd", type=str, help="Relative path to the .inpcrd file.")
parser.add_argument("seed", type=int, help="The seed.")
parser.add_argument("equil_steps", type=int, help="The number of equilibration steps.")
parser.add_argument("prod_steps", type=int, help="The number of production steps.")
parser.add_argument("write_freq", type=int, help="CSV and DCD write frequency.")

# Parse the arguments
args = parser.parse_args()

# Initialize
dihedral_classifier = iuppiter.AmberDihedralClassifier()

context = iuppiter.Context(dihedral_classifier)
context.load_amber(args.prmtop, args.inpcrd)
context.initialize(context.system_topology)

mask_phi = context.df_bonds["dihedral_type"] == iuppiter.DihedralType.PROTEIN_PHI
mask_psi = context.df_bonds["dihedral_type"] == iuppiter.DihedralType.PROTEIN_PSI
rbs = context.assign_rigid_bodies((mask_phi | mask_psi).to_numpy())
spec = context.build_rbs_spec(rbs)
context.initialize_rbs(spec)

# print(rbs)
