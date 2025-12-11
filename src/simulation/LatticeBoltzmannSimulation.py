"""
LatticeBoltzmannSimulation is a two-dimensional lattice-Boltzmann "wind tunnel" simulation
This code is copied and adapted from:
https://physics.weber.edu/schroeder/fluids/
https://physics.weber.edu/schroeder/fluids/LatticeBoltzmannDemo.py.txt
"""

import numpy as np

height = 80             # lattice dimensions
width = 200
viscosity = 0.02          # fluid viscosity
omega = 1 / (3*viscosity + 0.5) # "relaxation" parameter
u0 = 0.1                  # initial and in-flow speed
four9ths = 4.0/9.0        # abbreviations for lattice-Boltzmann weight factors
one9th   = 1.0/9.0
one36th  = 1.0/36.0

"""Initializes the LBM state with a random barrier shift."""
def init_lbm_small(H, W):
    n0 = four9ths * (np.ones((H,W)) - 1.5*u0**2)
    nN = one9th * (np.ones((H,W)) - 1.5*u0**2)
    nS = one9th * (np.ones((H,W)) - 1.5*u0**2)
    nE = one9th * (np.ones((H,W)) + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nW = one9th * (np.ones((H,W)) - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nNE = one36th * (np.ones((H,W)) + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nSE = one36th * (np.ones((H,W)) + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nNW = one36th * (np.ones((H,W)) - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nSW = one36th * (np.ones((H,W)) - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    rho = n0 + nN + nS + nE + nW + nNE + nSE + nNW + nSW
    ux = (nE + nNE + nSE - nW - nNW - nSW) / rho
    uy = (nN + nNE + nNW - nS - nSE - nSW) / rho
    barrier = np.zeros((H,W), bool)
    # small random shift of barrier midline for variability
    mid = W//2 + np.random.randint(-3,4)
    barrier[(H//2)-8:(H//2)+8, mid] = True
    barrierN = np.roll(barrier,  1, axis=0)
    barrierS = np.roll(barrier, -1, axis=0)
    barrierE = np.roll(barrier,  1, axis=1)
    barrierW = np.roll(barrier, -1, axis=1)
    barrierNE = np.roll(barrierN,  1, axis=1)
    barrierNW = np.roll(barrierN, -1, axis=1)
    barrierSE = np.roll(barrierS,  1, axis=1)
    barrierSW = np.roll(barrierS, -1, axis=1)
    return dict(n0=n0,nN=nN,nS=nS,nE=nE,nW=nW,nNE=nNE,nNW=nNW,nSE=nSE,nSW=nSW,
                rho=rho, ux=ux, uy=uy,
                barrier=barrier, barrierN=barrierN, barrierS=barrierS, barrierE=barrierE, barrierW=barrierW,
                barrierNE=barrierNE, barrierNW=barrierNW, barrierSE=barrierSE, barrierSW=barrierSW)

"""Performs the streaming step using state dictionary."""
def stream(state):
    nN = state['nN']; nNE = state['nNE']; nNW = state['nNW']
    nS = state['nS']; nSE = state['nSE']; nSW = state['nSW']
    nE = state['nE']; nW = state['nW']
    nN  = np.roll(nN,   1, axis=0); nNE = np.roll(nNE,  1, axis=0); nNW = np.roll(nNW,  1, axis=0)
    nS  = np.roll(nS,  -1, axis=0); nSE = np.roll(nSE, -1, axis=0); nSW = np.roll(nSW, -1, axis=0)
    nE  = np.roll(nE,   1, axis=1); nNE = np.roll(nNE,  1, axis=1); nSE = np.roll(nSE,  1, axis=1)
    nW  = np.roll(nW,  -1, axis=1); nNW = np.roll(nNW, -1, axis=1); nSW = np.roll(nSW, -1, axis=1)
    barrier = state['barrier']; barrierN = state['barrierN']; barrierS = state['barrierS']
    barrierE = state['barrierE']; barrierW = state['barrierW']
    barrierNE = state['barrierNE']; barrierNW = state['barrierNW']; barrierSE = state['barrierSE']; barrierSW = state['barrierSW']
    nN[barrierN] = state['nS'][barrier]; nS[barrierS] = state['nN'][barrier]
    nE[barrierE] = state['nW'][barrier]; nW[barrierW] = state['nE'][barrier]
    nNE[barrierNE] = state['nSW'][barrier]; nNW[barrierNW] = state['nSE'][barrier]
    nSE[barrierSE] = state['nNW'][barrier]; nSW[barrierSW] = state['nNE'][barrier]
    state['nN']=nN; state['nNE']=nNE; state['nNW']=nNW; state['nS']=nS; state['nSE']=nSE; state['nSW']=nSW; state['nE']=nE; state['nW']=nW

"""Performs the collision step and updates macro variables/BCs."""
def collide(state):
    n0 = state['n0']; nN=state['nN']; nS=state['nS']; nE=state['nE']; nW=state['nW']
    nNE=state['nNE']; nNW=state['nNW']; nSE=state['nSE']; nSW=state['nSW']
    rho = n0 + nN + nS + nE + nW + nNE + nSE + nNW + nSW
    ux = (nE + nNE + nSE - nW - nNW - nSW) / rho
    uy = (nN + nNE + nNW - nS - nSE - nSW) / rho
    ux2 = ux*ux; uy2 = uy*uy; u2 = ux2+uy2; omu215 = 1 - 1.5*u2; uxuy=ux*uy
    n0 = (1-omega)*n0 + omega * four9ths * rho * omu215
    nN = (1-omega)*nN + omega * one9th * rho * (omu215 + 3*uy + 4.5*uy2)
    nS = (1-omega)*nS + omega * one9th * rho * (omu215 - 3*uy + 4.5*uy2)
    nE = (1-omega)*nE + omega * one9th * rho * (omu215 + 3*ux + 4.5*ux2)
    nW = (1-omega)*nW + omega * one9th * rho * (omu215 - 3*ux + 4.5*ux2)
    nNE = (1-omega)*nNE + omega * one36th * rho * (omu215 + 3*(ux+uy) + 4.5*(u2+2*uxuy))
    nNW = (1-omega)*nNW + omega * one36th * rho * (omu215 + 3*(-ux+uy) + 4.5*(u2-2*uxuy))
    nSE = (1-omega)*nSE + omega * one36th * rho * (omu215 + 3*(ux-uy) + 4.5*(u2-2*uxuy))
    nSW = (1-omega)*nSW + omega * one36th * rho * (omu215 + 3*(-ux-uy) + 4.5*(u2+2*uxuy))
    # Inflow boundary conditions
    nE[:,0] = one9th * (1 + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nW[:,0] = one9th * (1 - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nNE[:,0] = one36th * (1 + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nSE[:,0] = one36th * (1 + 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nNW[:,0] = one36th * (1 - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    nSW[:,0] = one36th * (1 - 3*u0 + 4.5*u0**2 - 1.5*u0**2)
    state['n0']=n0; state['nN']=nN; state['nS']=nS; state['nE']=nE; state['nW']=nW; state['nNE']=nNE; state['nNW']=nNW; state['nSE']=nSE; state['nSW']=nSW
    state['rho']=rho; state['ux']=ux; state['uy']=uy

"""Compute vorticity (curl of velocity field)"""
def curl(ux, uy):
    return np.roll(uy,-1,axis=1) - np.roll(uy,1,axis=1) - np.roll(ux,-1,axis=0) + np.roll(ux,1,axis=0)