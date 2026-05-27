from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import parmed as pmd

from iuppiter.amber_dihedral_classifier import AmberDihedralClassifier

from . import prmtop_reader, topology
from .amber_dihedral_types import DihedralType
from .iuppiter_bindings import Context as _Context
from .iuppiter_bindings import RBSSpec, SystemTopology
from .molecule_prototype import MoleculePrototype
from .secondary_structure import DSSPCode


@dataclass
class RigidBodyAssignment:
    atom_body_idx: np.ndarray  # (n_atoms,) int64  -- body index per atom
    n_bodies: int
    atom_is_inboard: (
        np.ndarray
    )  # (n_atoms,) bool   -- atom is inboard across a PIN joint
    atom_is_outboard: (
        np.ndarray
    )  # (n_atoms,) bool   -- atom is outboard across a PIN joint
    shake_pairs: list[tuple[int, int]] = field(default_factory=list)


class Context(_Context):
    system_topology: SystemTopology
    dihedral_classifier: AmberDihedralClassifier
    df_bonds: pd.DataFrame

    def __init__(self, dihedral_classifier: AmberDihedralClassifier) -> None:
        super().__init__()
        self.dihedral_classifier = dihedral_classifier

    def load_amber(
        self, prmtop_path: str | os.PathLike[str], inpcrd_path: str | os.PathLike[str]
    ) -> None:
        """
        Reads an AMBER parameter/topology file (`.prmtop`) and coordinate file (`.inpcrd` or `.rst7`) and creates a `SystemTopology` object that can be used to initialize a `Context`.

        Parameters
        ----------
        prmtop_path : str or os.PathLike
            Path to the AMBER parameter/topology file (`.prmtop`).
        inpcrd_path : str or os.PathLike
            Path to the AMBER coordinate file (`.inpcrd` or `.rst7`).

        Returns
        -------
        None
        """
        self.system_topology = SystemTopology()

        # Parse files and do typing
        parm_file = prmtop_reader.parse_prmtop(prmtop_path)
        parm: pmd.amber.AmberParm = pmd.load_file(prmtop_path, xyz=inpcrd_path)

        # Look at NB fix
        self.system_topology.num_nb_types = parm.pointers["NTYPES"]
        self.system_topology.a_coef, self.system_topology.b_coef = (
            prmtop_reader.load_lj_coefs(
                parm_file["raw_data"],
                self.system_topology.num_nb_types,
            )
        )

        # parm.split() groups molecules by topology identity.
        # Each entry is a 2-tuple:
        #
        #   (prototype_structure, instance_indices)
        #
        #   prototype_structure : parmed.Structure
        #       One representative copy of this molecule type, used to parse
        #       atoms, bonds, angles, and torsions.
        #
        #   instance_indices : list[int]
        #       Positions of every occurrence of this molecule type in the full
        #       system.  For example, [0, 3, 5] means copies 0, 3, and 5 in the
        #       topology belong to this type.
        #
        # Example for a box of 2 protein chains + 150 water molecules:
        #
        #   parm_prototypes[0] -> (protein_struct, [0, 1])
        #   parm_prototypes[1] -> (water_struct,   [2, 3, ..., 151])
        parm_prototypes: list[tuple[pmd.amber.AmberParm, list[int]]] = parm.split()

        # Build one MoleculePrototype per unique type.  Parsing bonds/angles/
        # torsions is expensive, so we do it once here and reuse across all
        # instances of the same type.
        molecule_prototypes = [
            MoleculePrototype(mol_struct, self.dihedral_classifier)
            for mol_struct, _ in parm_prototypes
        ]

        # Flatten into a (instance_index, prototype_index) list, then sort by
        # instance_index so the order matches the original topology.
        molecules: list[tuple[int, int]] = [
            (instance_index, prototype_index)
            for prototype_index, (_, instance_indices) in enumerate(parm_prototypes)
            for instance_index in instance_indices
        ]
        molecules.sort(key=lambda x: x[0])

        COLUMNS: dict[str, str | type] = {
            "atom1_idx": np.int32,
            "atom2_idx": np.int32,
            "molecule_idx": np.int32,
            "dihedral_type": pd.CategoricalDtype(categories=list(DihedralType)),
            "is_ring_closing": bool,
            "dss": pd.CategoricalDtype(categories=list(DSSPCode)),
            "residue_name": str,
            "residue_idx": np.int32,
        }
        self.df_bonds = pd.DataFrame(columns=COLUMNS)

        # ---- Local accumulators -------------------------------------------------
        # One plain Python list per output attribute.  Everything is built here,
        # then pushed to the topology at the end via setattr.
        acc: dict[str, list] = {}
        for spec in topology._RANGE_SPECS:
            acc[spec.begin] = []
            acc[spec.end] = []
        for fspec in topology._FIELD_SPECS:
            acc.setdefault(fspec.sys_attr, [])

        counters: dict[str, int] = {spec.counter: 0 for spec in topology._RANGE_SPECS}

        for instance_idx, prototype_idx in molecules:
            proto: MoleculePrototype = molecule_prototypes[prototype_idx]
            atom_off: int = counters["num_atoms"]

            # 1. Begin markers
            for spec in topology._RANGE_SPECS:
                acc[spec.begin].append(counters[spec.counter])

            # 2. Field data
            for fspec in topology._FIELD_SPECS:
                src: list = getattr(proto, fspec.proto_attr)
                dst: list = acc[fspec.sys_attr]

                if not fspec.atom_offset:
                    dst.extend(src)
                else:
                    dst.extend(x + atom_off for x in src)

            # 3. Advance counters
            for spec in topology._RANGE_SPECS:
                counters[spec.counter] += getattr(proto, spec.proto_count)

            # 4. End markers
            for spec in topology._RANGE_SPECS:
                acc[spec.end].append(counters[spec.counter])

            # 5. Update bond DataFrame
            for i in range(proto.num_bonds):
                entry = {
                    "atom1_idx": [proto.bonds_i[i]],
                    "atom2_idx": [proto.bonds_j[i]],
                    "molecule_idx": [instance_idx],
                    "dihedral_type": [proto.bonds_dihedral_type[i]],
                    "is_ring_closing": [proto.bonds_is_ring_closing[i]],
                    "dss": [proto.bonds_secondary_structure[i]],
                    "residue_name": ["UNK"],
                    "residue_idx": [-1],
                }
                self.df_bonds = pd.concat(
                    [self.df_bonds, pd.DataFrame(entry)],
                    ignore_index=True,
                )

        # ---- Flush accumulators to topology -------------------------------------
        # pybind11 def_readwrite uses copy-in / copy-out semantics: the getter
        # returns a Python copy of the C++ vector, not a reference.  Any
        # modification to that copy (append, extend, +=) is silently discarded.
        # The only reliable write path is a direct assignment that triggers
        # __setattr__, i.e. ``topology.attr = value`` or equivalently setattr().
        # Since SystemTopology() default-constructs with all vectors empty,
        # we can set each attribute directly to the accumulated list.
        for attr, data in acc.items():
            setattr(self.system_topology, attr, data)
        for counter, value in counters.items():
            setattr(self.system_topology, counter, value)
        self.system_topology.num_molecules = len(molecules)

        cmap_data = prmtop_reader.load_cmap(parm_file["raw_data"], parm)
        for attr, val in cmap_data.items():
            setattr(self.system_topology, attr, val)

        return

    def assign_rigid_bodies(
        self,
        flexible_mask: np.ndarray,
    ) -> RigidBodyAssignment:
        """
        Partition atoms into rigid bodies and derive the kinematic tree.

        Given a boolean selection mask over the bond table, bonds for which
        flexible_mask[i] == True are treated as PIN joints (one rotational
        degree of freedom).  All remaining bonds are rigid and merge their
        two endpoint atoms into the same rigid body.

        Algorithm
        ---------
        The assignment proceeds in four passes.

        Pass 1 -- Union-Find (rigid bond merging)
            For every rigid, non-ring-closing bond (i, j) with
            molecule_idx[i] == molecule_idx[j], the two atoms are merged
            into the same component.  The molecule guard ensures that atoms
            belonging to different molecules are never placed in the same
            body, even if the UF roots happen to be equal numerically.

        Pass 2 -- Label compression
            Each UF component is mapped to a compact body index in
            [0, n_bodies).  The compound key (molecule_idx, UF_root) is
            used so that components from different molecules never alias.

        Pass 3 -- SHAKE constraints
            Rigid ring-closing bonds whose two endpoint atoms landed in
            different bodies after Pass 1 cannot be satisfied by the
            kinematic tree.  They are recorded as distance constraints
            (SHAKE pairs).

        Pass 4 -- Kinematic tree (BFS on body graph)
            The flexible bonds define edges between bodies.  A breadth-
            first traversal, seeded independently at every disconnected
            component, orients each tree edge from parent to child.
            For tree edge k the inboard atom is the endpoint on the parent
            body; the outboard atom is the endpoint on the child body.
            Loop-closing flexible bonds (back-edges in the BFS) are left
            with inboard == outboard == -1.

        Parameters
        ----------
        flexible_mask : ndarray of bool, shape (n_bonds,)
            True  -> bond is a PIN joint; the two atoms remain in
                    separate bodies and define a joint.
            False -> bond is rigid; atoms are merged into one body
                    (unless it is a ring-closing bond, see Pass 3).

        Returns
        -------
        RigidBodyAssignment
            atom_body_idx       : (n_atoms,)  body index per atom.
            n_bodies            : int         total body count.
            joint_atom_inboard  : (n_joints,) inboard  atom per joint.
            joint_atom_outboard : (n_joints,) outboard atom per joint.
            shake_pairs         : list of (int, int) SHAKE constraint pairs.
        """
        n_atoms = self.system_topology.num_atoms
        rigid_mask = ~flexible_mask

        atom1 = self.df_bonds["atom1_idx"].to_numpy(dtype=np.int64)
        atom2 = self.df_bonds["atom2_idx"].to_numpy(dtype=np.int64)
        is_ring_closing = self.df_bonds["is_ring_closing"].to_numpy(dtype=bool)
        mol_per_bond = self.df_bonds["molecule_idx"].to_numpy(dtype=np.int64)

        atom_molecule_idx = np.full(n_atoms, -1, dtype=np.int64)
        atom_molecule_idx[atom1] = mol_per_bond
        atom_molecule_idx[atom2] = mol_per_bond

        # ------------------------------------------------------------------
        # Pass 1: Union-Find over rigid non-ring-closing bonds
        # ------------------------------------------------------------------
        parent = np.arange(n_atoms, dtype=np.int64)
        rank = np.zeros(n_atoms, dtype=np.int32)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1

        for idx in np.where(rigid_mask & ~is_ring_closing)[0]:
            a, b = atom1[idx], atom2[idx]
            if atom_molecule_idx[a] == atom_molecule_idx[b]:
                union(a, b)

        # ------------------------------------------------------------------
        # Pass 2: compact body labels -- key = (molecule_idx, UF_root)
        # ------------------------------------------------------------------
        label_map: dict[tuple[int, int], int] = {}
        atom_body = np.empty(n_atoms, dtype=np.int64)

        for i in range(n_atoms):
            key = (int(atom_molecule_idx[i]), find(i))
            if key not in label_map:
                label_map[key] = len(label_map)
            atom_body[i] = label_map[key]

        n_bodies = len(label_map)

        # ------------------------------------------------------------------
        # Pass 3: SHAKE constraints from rigid ring-closing bonds
        # ------------------------------------------------------------------
        shake_pairs: list[tuple[int, int]] = []
        for idx in np.where(rigid_mask & is_ring_closing)[0]:
            a, b = int(atom1[idx]), int(atom2[idx])
            if atom_body[a] != atom_body[b]:
                shake_pairs.append((a, b))

        # ------------------------------------------------------------------
        # Pass 4: BFS on body graph -- mark inboard/outboard atoms directly
        #
        # Adjacency entry: (neighbor_body, atom_on_self, atom_on_neighbor)
        # When BFS traverses parent -> child, atom_on_self   = inboard atom,
        #                                     atom_on_neighbor = outboard atom.
        # ------------------------------------------------------------------
        body_adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_bodies)]
        for idx in np.where(flexible_mask)[0]:
            a, b = int(atom1[idx]), int(atom2[idx])
            ba, bb = int(atom_body[a]), int(atom_body[b])
            if ba != bb:
                body_adj[ba].append((bb, a, b))
                body_adj[bb].append((ba, b, a))

        atom_is_inboard = np.zeros(n_atoms, dtype=bool)
        atom_is_outboard = np.zeros(n_atoms, dtype=bool)

        visited = np.zeros(n_bodies, dtype=bool)
        queue = deque()

        for root in range(n_bodies):
            if visited[root]:
                continue
            visited[root] = True
            queue.append(root)
            while queue:
                parent_body = queue.popleft()
                for child_body, inboard_atom, outboard_atom in body_adj[parent_body]:
                    if visited[child_body]:
                        continue
                    visited[child_body] = True
                    atom_is_inboard[inboard_atom] = True
                    atom_is_outboard[outboard_atom] = True
                    queue.append(child_body)

        return RigidBodyAssignment(
            atom_body_idx=atom_body,
            n_bodies=n_bodies,
            atom_is_inboard=atom_is_inboard,
            atom_is_outboard=atom_is_outboard,
            shake_pairs=shake_pairs,
        )

    def build_rbs_spec(self, rba: RigidBodyAssignment) -> RBSSpec:
        """
        Compute all geometry needed to initialise the C++ RigidBodySystem
        and pack it into an RBSSpec.

        No C++ simulation objects are created here.  The returned spec is
        passed verbatim to self.initialize_rbs(), which constructs, owns,
        and never exposes the RigidBodySystem to Python.

        Body frame convention
        ---------------------
        Every body frame has identity rotation at t=0 (world-aligned).
        Non-root origin = outboard joint atom position.
        Root origin     = centroid of the body's atoms.

        x_ref derivation
        ----------------
        FK at q=0: X_world[c] = X_world[p] @ I @ X_ref[c]
        => X_ref[c] = [[I | o_c - o_p]].
        Root bodies: X_ref = [[I | o_root]] (absolute Ground offset).
        """
        n_atoms = self.system_topology.num_atoms
        n_bodies = rba.n_bodies

        pos = np.column_stack(
            [
                np.asarray(self.system_topology.atoms_x, dtype=np.float64),
                np.asarray(self.system_topology.atoms_y, dtype=np.float64),
                np.asarray(self.system_topology.atoms_z, dtype=np.float64),
            ]
        )
        masses = np.asarray(self.system_topology.atoms_mass, dtype=np.float64)

        # ------------------------------------------------------------------
        # Group atoms by body
        # ------------------------------------------------------------------
        body_atoms: list[list[int]] = [[] for _ in range(n_bodies)]
        for i in range(n_atoms):
            body_atoms[int(rba.atom_body_idx[i])].append(i)

        # ------------------------------------------------------------------
        # Outboard -> inboard partner lookup from the bond table
        # ------------------------------------------------------------------
        atom1 = self.df_bonds["atom1_idx"].to_numpy(dtype=np.int64)
        atom2 = self.df_bonds["atom2_idx"].to_numpy(dtype=np.int64)

        inboard_of_outboard: dict[int, int] = {}
        for idx in range(len(self.df_bonds)):
            a, b = int(atom1[idx]), int(atom2[idx])
            if rba.atom_is_outboard[a] and rba.atom_is_inboard[b]:
                inboard_of_outboard[a] = b
            elif rba.atom_is_outboard[b] and rba.atom_is_inboard[a]:
                inboard_of_outboard[b] = a

        # ------------------------------------------------------------------
        # Per-body parent, inboard atom, outboard atom
        # ------------------------------------------------------------------
        body_parent = np.full(n_bodies, -1, dtype=np.int32)
        body_a_in = np.full(n_bodies, -1, dtype=np.int64)
        body_a_out = np.full(n_bodies, -1, dtype=np.int64)

        for b in range(n_bodies):
            for gi in body_atoms[b]:
                if not rba.atom_is_outboard[gi]:
                    continue
                a_in = inboard_of_outboard.get(gi, -1)
                if a_in == -1:
                    raise ValueError(
                        f"Outboard atom {gi} (body {b}) has no inboard "
                        "partner in the bond table."
                    )
                body_a_out[b] = gi
                body_a_in[b] = a_in
                body_parent[b] = int(rba.atom_body_idx[a_in])
                break

        # ------------------------------------------------------------------
        # Body frame origins
        # ------------------------------------------------------------------
        body_origin = np.zeros((n_bodies, 3), dtype=np.float64)
        for b in range(n_bodies):
            a_out = int(body_a_out[b])
            if a_out != -1:
                body_origin[b] = pos[a_out]
            elif body_atoms[b]:
                body_origin[b] = pos[body_atoms[b]].mean(axis=0)

        # ------------------------------------------------------------------
        # Topological sort (BFS, parents before children)
        # ------------------------------------------------------------------
        children: list[list[int]] = [[] for _ in range(n_bodies)]
        for b in range(n_bodies):
            p = int(body_parent[b])
            if p >= 0:
                children[p].append(b)

        topo_order: list[int] = []
        queue: deque[int] = deque(b for b in range(n_bodies) if body_parent[b] == -1)
        while queue:
            b = queue.popleft()
            topo_order.append(b)
            queue.extend(children[b])

        assert len(topo_order) == n_bodies, "Body graph is disconnected or cyclic."

        topo_rank = np.empty(n_bodies, dtype=np.int32)
        for rank, b in enumerate(topo_order):
            topo_rank[b] = rank

        # ------------------------------------------------------------------
        # atom_rbs_idx: global atom index -> body-grouped packed index
        # ------------------------------------------------------------------
        atom_rbs_idx = np.empty(n_atoms, dtype=np.int32)
        rbs_cursor = 0
        for b in topo_order:
            for gi in body_atoms[b]:
                atom_rbs_idx[gi] = rbs_cursor
                rbs_cursor += 1

        # ------------------------------------------------------------------
        # Accumulate into plain Python lists
        # ------------------------------------------------------------------
        WELD, PIN = 0, 1
        n_q = sum(1 for b in topo_order if body_parent[b] >= 0)

        _body_parent: list[int] = []
        _body_jtype: list[int] = []
        _body_axis: list[float] = []
        _body_x_ref: list[float] = []
        _body_mass: list[float] = []

        for rank, b in enumerate(topo_order):
            parent_b = int(body_parent[b])
            _body_parent.append(topo_rank[parent_b] if parent_b >= 0 else -1)

            if parent_b >= 0:
                _body_jtype.append(PIN)
                a_in = int(body_a_in[b])
                a_out = int(body_a_out[b])
                axis = pos[a_out] - pos[a_in]
                norm = np.linalg.norm(axis)
                if norm < 1.0e-10:
                    raise ValueError(
                        f"Body {b}: joint atoms {a_in} and {a_out} are "
                        f"coincident ({norm:.3e} nm); cannot define PIN axis."
                    )
                _body_axis.extend((axis / norm).tolist())
                translation = body_origin[b] - body_origin[parent_b]
            else:
                _body_jtype.append(WELD)
                _body_axis.extend([0.0, 0.0, 1.0])
                translation = body_origin[b]

            xr = np.eye(4, dtype=np.float64)
            xr[0, 3] = translation[0]
            xr[1, 3] = translation[1]
            xr[2, 3] = translation[2]
            _body_x_ref.extend(xr.ravel().tolist())
            _body_mass.append(float(masses[body_atoms[b]].sum()))

        _atom_body: list[int] = []
        _atom_station_x: list[float] = []
        _atom_station_y: list[float] = []
        _atom_station_z: list[float] = []
        _atom_mass: list[float] = []
        _atom_is_inboard: list[bool] = []
        _atom_is_outboard: list[bool] = []

        for b in topo_order:
            for gi in body_atoms[b]:
                station = pos[gi] - body_origin[b]
                _atom_body.append(int(topo_rank[b]))
                _atom_station_x.append(float(station[0]))
                _atom_station_y.append(float(station[1]))
                _atom_station_z.append(float(station[2]))
                _atom_mass.append(float(masses[gi]))
                _atom_is_inboard.append(bool(rba.atom_is_inboard[gi]))
                _atom_is_outboard.append(bool(rba.atom_is_outboard[gi]))

        _con_i: list[int] = []
        _con_j: list[int] = []
        _con_d0: list[float] = []

        for ga_i, ga_j in rba.shake_pairs:
            _con_i.append(int(atom_rbs_idx[ga_i]))
            _con_j.append(int(atom_rbs_idx[ga_j]))
            _con_d0.append(float(np.linalg.norm(pos[ga_i] - pos[ga_j])))

        # ------------------------------------------------------------------
        # Assign all fields at once (pybind11 vectors require full assignment)
        # ------------------------------------------------------------------
        spec = RBSSpec()
        spec.num_bodies = n_bodies
        spec.num_atoms = n_atoms
        spec.num_constraints = len(rba.shake_pairs)
        spec.num_q = n_q

        spec.body_parent = _body_parent
        spec.body_joint_type = _body_jtype
        spec.body_axis = _body_axis
        spec.body_x_ref = _body_x_ref
        spec.body_mass = _body_mass

        spec.q0 = [0.0] * n_q
        spec.q_is_angle = [True] * n_q

        spec.atom_rigid_body_index = _atom_body
        spec.atom_station_x = _atom_station_x
        spec.atom_station_y = _atom_station_y
        spec.atom_station_z = _atom_station_z
        spec.atom_mass = _atom_mass
        spec.atom_is_inboard = _atom_is_inboard
        spec.atom_is_outboard = _atom_is_outboard

        spec.constraint_i = _con_i
        spec.constraint_j = _con_j
        spec.constraint_distance = _con_d0

        return spec
