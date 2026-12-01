'''
Ideas:
- Try out Daisyworld example that keeps temperature constant even if iDeltaQ is varied
- Try dynamic changes of IDeltaQ and sigma. Maybe pre-specify their time series
- Set up a few standard examples to see where dynamics leads
- Try out a recovery from the loss of a population.
- Try out a boost following from influx of energy to a steady state
- Try out what happens when pathways open or close
- Demonstrate that change in entropy > 0.
'''
import numpy as np
from enum import Enum

print ("Simple EoT simulation running...")
NumSteps = 2000
NumLevels= 8
StepSize = 0.001

# Add dynamic energy modulation
IDeltaQMod = [1. if t < 200. or t > 700. else 5. for t in range(NumSteps)]
# IDeltaQMod = [1. for t in range (NumSteps)]

# G all positive
# G = [2.**j for j in range(NumLevels)]
G = [j*1.0+1.0 for j in range(NumLevels)]
print ("G =", G)

# sigma is the K x K matrix representing reaction pathways
# Higher numbers represent pathways with higher capacity
# sigma_jk > 0 represents open reaction pathway k->j

sigma = [[1. * (j+1)] + [0. for k in range(NumLevels-1)] for j in range(NumLevels)]  
#sigma = [[1. * j] + [0. for k in range(NumLevels-1)] for j in range(NumLevels)]

# by hand
sigma = [[1.,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,4.0,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,4.0,6.0,0.5,0.5,0.5,0.5,0.5],
         [2.,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
         [2.,4.0,0.5,8.0,0.5,0.5,0.5,0.5]]
print("Sigma = ", sigma)

# With quanta being the only constituents it should be enough to specify
# for each level j how many quanta per constituent at that level

n = [1. * (j+1) for j in range(NumLevels)]
print("n = ", n)
# IDeltaQ_jk represents the external energy available for reaction N_k -> N_j
# IDeltaQ_jk > 0 means that the system absorbes heat from the outside
# IDeltaQ_jk < 0 means that the system emits heat to the outside
# absorption and emission of quanta must be energetically opposite to each other, i.e., the matrix is antisymmetric

# IDeltaQ = [[1. * 2.**j] + [0. for k in range(NumLevels-1)] for j in range(NumLevels)]
# IDeltaQ = [[1. * (j+1)] + [0. for k in range(NumLevels-1)] for j in range(NumLevels)]

# by hand
IDeltaQ = [[0.,-1.,-2.,-3.,-4.,-5.,-6.,0.0],
           [1.,0.0,0.0,-2.,0.0,-2.,0.0,-2.],
           [2.,0.0,0.0,0.0,0.0,-3.,0.0,0.0],
           [3.,2.0,0.0,0.0,0.0,0.0,-3.,-4.],
           [4.,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
           [5.,2.0,3.0,0.0,0.0,0.0,0.0,-6.],
           [6.,0.0,0.0,3.0,0.0,0.0,0.0,0.0],
           [0.,2.0,0.0,4.0,0.0,6.0,0.0,0.0]]
'''
IDeltaQ = [[0.,-1.,-2.,-3.,-4.,-5.,-6.,-7.],
           [1.,0.,0.,0.,0.,0.,0.,0.],
           [2.,0.,0.,0.,0.,0.,0.,0.],
           [3.,0.,0.,0.,0.,0.,0.,0.],
           [4.,0.,0.,0.,0.,0.,0.,0.],
           [5.,0.,0.,0.,0.,0.,0.,0.],
           [6.,0.,0.,0.,0.,0.,0.,0.],
           [7.,0.,0.,0.,0.,0.,0.,0.]]
'''
print("IDeltaQ = ", IDeltaQ)

N0 = [10000./(2.**j) for j in range(NumLevels)]

N0Total = np.sum([N0[j] * n[j] for j in range(NumLevels)])

print ("N0 =",N0)

# calcEntropy calculates the entropy of the system given
# level occupancies N, chemical potentials mu, and average energy KBT
# Total energy ST, divide by T to get S
def calcEntropy(N, mu, KBT, t):
  S = 0.0 
  for j in range(NumLevels):
    Sj = 0.0
    for k in range(NumLevels): 
      Sj += (-(mu[j] - mu[k]) + IDeltaQ[j][k]) * IDeltaQMod[t]
    S += N[j] * (Sj + KBT)/KBT
  return S

# calcKBT(N) calculates the average energy KBT of the system given
# level occupancies N and level energies G

def calcKBT(N):
  ETotal = 0.0
  NTotal = 0.0
  for j in range(NumLevels):
    ETotal += N[j] * G[j]
    NTotal += N[j]
  return ETotal / NTotal

# calcMu(N, KBT) calculates chemical potentials mu given
# level occupancies N and average energy KBT (and level energies G)
def calcMu(N, KBT):
  mu = [0.0 for i in range(NumLevels)]
  for j in range(NumLevels):
    mu[j] = G[j] + KBT * max([np.log(N[j]), 0.0]) # avoid -infinity
  return mu

def calcPot(N, KBT):
  pot = [0.0 for i in range(NumLevels)]
  for j in range(NumLevels):
    if N[j] > 0: 
      pot[j] = G[j]/KBT + max([np.log(N[j]), 0.0]) # avoid -infinity
  return pot

def softMax(b):
  bExp = [np.exp(b[j]) for j in range(NumLevels)]
  return bExp / (np.sum(bExp))

# Update N - Softmax version
def updateN(N, mu, KBT, t):
  b = [np.log( N[j] * n[j] / N0Total) for j in range(NumLevels)] # softmax scores
  bNew = b[:]
  sm = softMax(b)
  bDeltaj = 0.
  for j in range(NumLevels):
    dbj = 0.
    for l in range(NumLevels):
      dbl = 0.
      for k in range(NumLevels):
        dbl += sigma[l][k] * n[l] * sigma[l][k] * (-(mu[l] - mu[k]) + IDeltaQ[l][k]) * IDeltaQMod[t]
      dbj += dbl * sm[l] * ( (1. if j==l else 0.) - sm[j] )
    delta = StepSize * (1.0 / KBT) * dbj
    bNew[j] += delta
  NNew = [( N0Total / n[j] ) * softMax(bNew)[j] for j in range(NumLevels)]  
  return NNew

# updateEntitiesTotal(N) calculates how many quanta there are in total given
# level occupancies N
# Caveat: This is only valid for a system where N_j -> j * N_1 

def updateEntitiesTotal(N):
  EntitiesTotal = 0.0
  for j in range(NumLevels):
    EntitiesTotal += n[j] * N[j]
  return EntitiesTotal

# Set up lists for logging data
TList = [i for i in range(NumSteps)]
SList = []
KBTList = []
NList = []
NTotalList = []
MuList = []
PotList = []
EntitiesTotalList = []

N = N0[:] # Initialise N (by value)

# Main loop through update steps
for t in range(NumSteps):
  EntitiesTotal = updateEntitiesTotal(N)
  KBT = calcKBT(N)
  mu = calcMu(N, KBT)
  pot = calcPot(N, KBT)
  NTotal = sum(N)
  S = calcEntropy(N, mu, KBT, t)

  SList.append(S)
  KBTList.append(KBT)
  NList.append(N)
  NTotalList.append(NTotal)
  MuList.append(mu)
  PotList.append(pot)
  EntitiesTotalList.append(EntitiesTotal)

  N = updateN(N, mu, KBT, t)

import matplotlib.pyplot as plt
import seaborn as sns

# Plot sigma
sns.heatmap(sigma, linewidth=0.5)
plt.xlabel("States")
plt.ylabel("States")
plt.title("Equation of Time - Mechanisms Sigma")
plt.show()

# Plot IDeltaQ
sns.heatmap(IDeltaQ, linewidth=0.5)
plt.xlabel("States")
plt.ylabel("States")
plt.title("Equation of Time - Energy Influx IDeltaQ")
plt.show()

# Plot Entropy
plt.plot(TList, SList, label="Entropy")

plt.xlabel("Time Steps")
plt.ylabel("Entropy")
plt.title("Equation of Time - Entropy")
plt.legend()
plt.show()

# Plot NTotal and EntitiesTotal
plt.plot(TList, NTotalList, label="CompositesTotal")
plt.plot(TList, EntitiesTotalList, label="EntitiesTotal")

plt.xlabel("Time Steps")
plt.ylabel("NTotal & EntitiesTotal")
plt.title("Equation of Time - NTotal & EntitiesTotal")
plt.legend()
plt.show()

# Plot KBT
plt.plot(TList, KBTList, label="KBT")

plt.xlabel("Time Steps")
plt.ylabel("KBT")
plt.title("Equation of Time - KBT")
plt.legend()
plt.show()

# Plot N
for j in range(NumLevels):
  plt.plot(TList, [NList[t][j] for t in range(NumSteps)], label="N"+str(j+1))
plt.xlabel("Time Steps")
plt.ylabel("N_j")
plt.title("Equation of Time - N_j")
plt.legend()
plt.show()

# Plot n
for j in range(NumLevels):
  plt.plot(TList, [n[j]*NList[t][j] for t in range(NumSteps)], label = "n" + str(j+1))
plt.xlabel("Time Steps")
plt.ylabel("Number n_j of entities per level")
plt.title("Equation of Time - entities per level")
plt.legend()
plt.show()

# Plot mu
for j in range(NumLevels):
  plt.plot(TList, [MuList[t][j] for t in range(NumSteps)], label="mu"+str(j+1))
plt.xlabel("Time Steps")
plt.ylabel("Chemical potential Mu")
plt.title("Equation of Time - Chemical potential Mu")
plt.legend()
plt.show()

# Plot pot
for j in range(NumLevels):
  plt.plot(TList, [PotList[t][j] for t in range(NumSteps)], label = "pot" + str(j+1))
plt.xlabel("Time Steps")
plt.ylabel("Potential Energy")
plt.title("Equation of Time - Potential Energy")
plt.legend()
plt.show()
