"""Numerical simulation of quantum kernel learning on a star-topology NMR register, with QuTiP.

spin_system: spin operators, pulses and thermal states of a register with several spin species.
qkqi_star:   double-layer star register that takes unitary operators as quantum inputs (section 4 of the paper).
"""
import numpy as np
from qutip import expect, partial_transpose, qeye, sigmax, sigmay, sigmaz, tensor


class spin_system:
    def __init__(self, n_species, n_spins, rel_g_ratios, B0):
        """
        Parameters:
        n_species (int): Number of spin species.
        n_spins (list of int): Number of spins of each species.
        rel_g_ratios (list of float): Relative gyromagnetic ratios of the species.
        B0 (float): Larmor frequency (Hz) of a species with relative gyromagnetic ratio 1.
        """
        self.n_species = n_species
        self.n_spins = n_spins
        self.larmour_freqs = [rel_g_ratios[i]*B0 for i in range(n_species)]

    # Spin operators ----------------------------------------------
    def Id(self):
        return tensor([qeye(2) for _ in range(sum(self.n_spins))])

    def single_spin(self, op, specie, i):
        """Operator op on the i-th spin of a species, identity on all other spins."""
        op_list = [qeye(2) for _ in range(sum(self.n_spins))]
        op_list[sum(self.n_spins[:specie]) + i] = op
        return tensor(op_list)

    def Ix(self, specie, i):
        return self.single_spin(sigmax()/2, specie, i)

    def Iy(self, specie, i):
        return self.single_spin(sigmay()/2, specie, i)

    def Iz(self, specie, i):
        return self.single_spin(sigmaz()/2, specie, i)

    def Ix_sum(self, specie):
        return sum(self.Ix(specie, i) for i in range(self.n_spins[specie]))

    def Iy_sum(self, specie):
        return sum(self.Iy(specie, i) for i in range(self.n_spins[specie]))

    def Iz_sum(self, specie):
        return sum(self.Iz(specie, i) for i in range(self.n_spins[specie]))

    # Thermal states ----------------------------------------------
    def specie_thermal_state(self, specie, beta):
        """Thermal state of one spin of a species."""
        H = -0.5 * self.larmour_freqs[specie] * sigmaz()
        rho_thermal = (-beta * H).expm()
        return rho_thermal / rho_thermal.tr()

    def specie_thermal_state_full(self, specie, beta):
        """Register with one species in its thermal state. The other species are left as identity (not normalized)."""
        op_list = [qeye(2) for _ in range(sum(self.n_spins))]
        start_idx = sum(self.n_spins[:specie])
        for i in range(self.n_spins[specie]):
            op_list[start_idx + i] = self.specie_thermal_state(specie, beta)
        return tensor(op_list)

    # Pulses ------------------------------------------------------
    def H_RF(self, specie, phi):
        return np.cos(phi)*self.Ix_sum(specie) + np.sin(phi)*self.Iy_sum(specie)

    def Rxy(self, specie, theta, phi):
        """Rotation of all spins of a species by the angle theta about the axis at angle phi in the x-y plane."""
        return (-1j * theta * self.H_RF(specie, phi)).expm()


class qkqi_star:
    def __init__(self, a1n, a2n, J1, J2, J3, e_factor):
        """
        Species 0 is the central spin C, species 1 the spins A and species 2 the spins B. Each A-B pair is one branch.

        Parameters:
        a1n (int): Number of A spins.
        a2n (int): Number of B spins.
        J1 (float): Coupling constant (Hz) between C and the A spins.
        J2 (float): Coupling constant (Hz) between the A and the B spin of a branch.
        J3 (float): Coupling constant (Hz) between C and the B spins.
        e_factor (float): Evolution time tau of the entangling unitary U_e, in units of 1/(2 J1), between 0 and 1.

        Attributes:
        ss (spin_system): Spin operators and pulses of the register.
        H (Qobj): Hamiltonian of the register.
        evolution (Qobj): Entangling unitary U_e.
        """
        self.a1n = a1n
        self.a2n = a2n
        self.J1 = J1
        self.J2 = J2
        self.J3 = J3
        self.e_factor = e_factor
        self.ss = spin_system(n_species=3, n_spins=[1, a1n, a2n], rel_g_ratios=[1, 1, 1], B0=500e6)

        self.H = 2*np.pi * J1 * self.ss.Iz_sum(0) * self.ss.Iz_sum(1)
        self.H = self.H + 2*np.pi * J3 * self.ss.Iz_sum(0) * self.ss.Iz_sum(2)
        if a1n == a2n:
            for i in range(a2n):
                self.H = self.H + 2*np.pi * J2 * self.ss.Iz(1, i) * self.ss.Iz(2, i)
        else:
            self.H = self.H + 2*np.pi * J2 * self.ss.Iz_sum(1) * self.ss.Iz_sum(2)

        self.evolution = self.generate_exp_evolutions()

    def refocused_evolution(self, time, specie):
        """Evolution under the couplings for the given time, with the couplings of one species refocused."""
        half = (-1j * self.H * time/2).expm()
        return self.ss.Rxy(specie, np.pi, np.pi) * half * self.ss.Rxy(specie, np.pi, 0) * half

    def generate_exp_evolutions(self):
        """Entangling unitary U_e: (pi/2)_y on C and on A, C-A evolution for the time tau, (pi/2)_x on A."""
        X1 = self.ss.Rxy(1, np.pi/2, 0)
        Y0 = self.ss.Rxy(0, np.pi/2, np.pi/2)
        Y1 = self.ss.Rxy(1, np.pi/2, np.pi/2)
        crot = self.refocused_evolution(1/(2*self.J1) * self.e_factor, specie=2)
        return X1 * crot * Y1 * Y0

    def input_unitary(self, theta, alpha):
        """Input unitary U(theta, alpha) on every branch of the register."""
        p1 = self.ss.Rxy(1, theta, np.pi/2)
        p2 = self.ss.Rxy(2, np.pi/2, 0)
        evolve = self.refocused_evolution(alpha/(np.pi*self.J2), specie=0)
        p3 = self.ss.Rxy(2, np.pi/2, np.pi/2)
        return p3 * evolve * p2 * p1

    def input_unitary_prep(self, theta, alpha):
        """Input unitary U(theta, alpha) as a two-qubit operator on one A-B pair."""
        p1 = (-1j * theta * tensor(sigmay()/2, qeye(2))).expm()
        p2 = (-1j * np.pi/2 * tensor(qeye(2), sigmax()/2)).expm()
        evolve = (-1j * 2*alpha * tensor(sigmaz()/2, sigmaz()/2)).expm()
        p3 = (-1j * np.pi/2 * tensor(qeye(2), sigmay()/2)).expm()
        return p3 * evolve * p2 * p1

    def qt_unitary(self, input_unitary):
        """Encoding V = U^dag U_e U of an input unitary U (equation (25))."""
        return input_unitary.dag() * self.evolution * input_unitary

    def unitary_Qkernel(self, thermal_state, input_unitary1, input_unitary2):
        """Quantum kernel of two input unitaries: magnitude of the signal of C after the kernel circuit."""
        V1, V2 = self.qt_unitary(input_unitary1), self.qt_unitary(input_unitary2)
        rho_new = V2.dag() * V1 * thermal_state * V1.dag() * V2
        return np.abs(expect(self.ss.Iz_sum(0), rho_new))

    # Labels: does the unitary entangle a thermal state of two qubits? ----
    def thermal_state_n_qubit(self, beta, omega, n):
        H = -0.5 * omega * sigmaz()
        rho_thermal = (-beta * H).expm()
        rho_thermal = rho_thermal / rho_thermal.tr()
        return tensor([rho_thermal for _ in range(n)])

    @staticmethod
    def logarithmic_negativity(rho):
        eigenvalues = partial_transpose(rho, [0, 1]).eigenenergies()
        negativity = np.sum(np.abs(eigenvalues[eigenvalues < 0]))
        return np.log2(2 * negativity + 1)
