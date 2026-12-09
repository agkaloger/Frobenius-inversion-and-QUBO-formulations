!pip install dimod
!pip install dwave-ocean-sdk
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import math
import time
import statistics as st
import scipy
import dimod
from dwave.samplers import SimulatedAnnealingSampler

#A routine computing the QUBO matrix for a given system A*x=b for a user-defined
#radix-2 representation with N1 integer qubits and N2 fractional qubits
def QUBO_Matrix(A,b,N1,N2):
  N=len(b)
  q=np.zeros([N,2*N*(N1+N2)])
  for i in range(N):
    for j in range(2*(N1+N2)):
      if j<N1:
        q[i][2*i*(N1+N2)+j]=2**(N1-1-j)
      elif N1<=j<N1+N2:
        q[i][2*i*(N1+N2)+j]=2**(N1-j-1)
      elif N1+N2<=j<2*N1+N2:
        q[i][2*i*(N1+N2)+j]=-2**(2*N1+N2-1-j)
      else:
        q[i][2*i*(N1+N2)+j]=-2**(2*N1+N2-j-1)
  Ad=np.matmul(A,q)
  M=len(q[0])
  #Ad=np.matmul(A,q)
  QQ=np.zeros([M,M])
  for k in range(M):
    for n in range(M):
        if k>n:
            continue
        if k==n:
           QQ[k][n]=sum(Ad[j][n]*(Ad[j][n]-2*b[j]) for j in range(N))
        else:
           QQ[k][n]=2*sum(Ad[i][k]*Ad[i][n] for i in range(N))
  return q,QQ

#R=[r_1,...,r_N] is a vector containing the positions of the scatterers.
#g=[g_1,...,g_N] is a vector containing the "strengths" associated to each scatterer.
#k is the wavenumber of the exterior
#The Foldy_Lax_QUBO returns the equivalent Foldy-Lax matrix used for QUBO formulations.
def Foldy_Lax_QUBO(R,g1,g2,k):
  #A=np.zeros([4,len(R),len(R)])
  #G=np.zeros([len(R),len(R)])
  A=np.zeros([2*len(R),2*len(R)])
  ReG=np.zeros([len(R),len(R)])
  ImG=np.zeros([len(R),len(R)])
  for i in range(len(R)):
    for j in range(len(R)):
      if i==j:
        ReG[i][j]=1
        ImG[i][j]=0
        #G[i][j]=1
        A[i][j]=1
        A[i+len(R)][j+len(R)]=-1
      else:
        ReG[i][j]=(g1[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)-g2[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
        ImG[i][j]=-(g1[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)+g2[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
        #G[i][j]=ReG[i][j]+1j*ImG[i][j]
        A[i][j]=ReG[i][j]
        A[i][j+len(R)]=ImG[i][j]
        A[i+len(R)][j]=ImG[i][j]
        A[i+len(R)][j+len(R)]=-ReG[i][j]
  return A

def Foldy_Lax_QUBO_Real(R,g1,g2,k):
  ReG=np.zeros([len(R),len(R)])
  for i in range(len(R)):
    for j in range(len(R)):
      if i==j:
        ReG[i][j]=1
      else:
        ReG[i][j]=g1[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)-g2[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)
  return ReG

def Foldy_Lax_QUBO_Imaginary(R,g1,g2,k):
  ImG=np.zeros([len(R),len(R)])
  for i in range(len(R)):
    for j in range(len(R)):
      if i==j:
        ImG[i][j]=0
      else:
        ImG[i][j]=-(g1[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)+g2[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
  return ImG

def QUBO_solution(A, b, N1, N2, seed=None):
    q, QQ = QUBO_Matrix(A, b, N1, N2)
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample_qubo(QQ, num_reads=6, seed=seed)
    beta_range_used = sampleset.info['beta_range']
    energy = sampleset.first.energy
    best_sample = sampleset.first.sample
    u = np.zeros(len(b))
    for i in range(len(b)):
        u[i] = np.dot(np.array([best_sample[j] for j in range(len(best_sample))]),q[i])
    return u, energy, beta_range_used
#Computes the vector evaluating the incident field at locations r=[r_1,...,r_N].
#k is the wavenumber of the medium.
#type can be either 'plane' and in that case a is the vector dictating the direction of the plane wave
#while for type 'spherical' a is the location of the point source emanating the spherical wave.
def Incident(r,a,k,type):
  b=np.zeros(2*len(r))
  if type=='plane':
    for i in range(len(r)):
      b[i]=math.cos(k*np.dot(r[i],a))
      b[i+len(r)]=math.sin(k*np.dot(r[i],a))
  if type=='spherical':
    for i in range(len(r)):
      b[i]=scipy.special.spherical_jn(0,k*np.linalg.norm(a-r[i]),derivative=False)
      b[i+len(r)]=scipy.special.spherical_nn(0,k*np.linalg.norm(a-r[i]),derivative=False)
  return b
#Creates locations. For type 'random' creates a random set of scatterers within
#a cube of size 2*distance.
#For type 'sphere' creates a random set of scatterers within a sphere of radius distance.
def Scatterers(number,distance,type):
  r=np.zeros([int(number),3])
  if type=='random':
    for i in range(int(number)):
      r[i][0]=np.random.uniform(-distance,distance)
      r[i][1]=np.random.uniform(-distance,distance)
      r[i][2]=np.random.uniform(-distance,distance)
  if type=='sphere':
    for i in range(int(number)):
      r[i][0]=distance*np.cos(2*np.pi*np.random.uniform(0,1))*np.sin(np.pi*np.random.uniform(0,1))
      r[i][1]=distance*np.sin(2*np.pi*np.random.uniform(0,1))*np.sin(np.pi*np.random.uniform(0,1))
      r[i][2]=distance*np.cos(np.pi*np.random.uniform(0,1))
  return r
#Creates a vector with the scattering coefficients for the problem.
#If type=='random', then alpha is the maximum value of the coefficients and
#the routine returns a real-valued vector.
#If type=='spheres', then alpha is the electric radius k*a, with k the medium's
#wavenumber and a the sphere's radius.
#The routine returns a numberx2 matrix with the first column having the
#real part and the second column having the imaginary part of the coefficients.
def Scattering_Coefficients(number,type,alpha):
  if type=='random':
    g=np.zeros(int(number))
    for i in range(int(number)):
      g[i]=np.random.uniform(0,alpha)
  if type=='spheres':
    g=np.zeros([int(number),2])
    for i in range(int(number)):
      g[i]=np.array([0.5*(np.cos(2*alpha)-1),-0.5*np.sin(2*alpha)])
  return g

#Returns the reduced QUBO systems
def Reduced_QUBO (R,g1,g2,k):
  ReG=Foldy_Lax_QUBO_Real(R,g1,g2,k)
  ImG=Foldy_Lax_QUBO_Imaginary(R,g1,g2,k)
  Msyn=ReG+np.matmul(np.matmul(ImG,np.linalg.inv(ReG)),ImG)
  return Msyn,ReG,ImG
#Returns the reduced known vectors
def Reduced_QUBO_vector(X,Y,b):
  Reb=np.zeros([int(len(b)/2)])
  Imb=np.zeros([int(len(b)/2)])
  for i in range(int(len(b)/2)):
    Reb[i]=b[i]
    Imb[i]=b[i+int(len(b)/2)]
  Rb=Reb+np.dot(np.matmul(Y,np.linalg.inv(X)),Imb)
  Ib=np.dot(np.matmul(Y,np.linalg.inv(X)),Reb)-Imb
  return Rb,Ib
#Returns the QUBO solution by means of the reduced system
#r is a vector containing the scatterer configuration (number of scatterers, cluster's topology, distance that refers to the qube withing the cluster lies).
#a refers to the source of incidence: point-source location (spherical wave incidence)
#or direction of propagation (plane wave incidence)
#k is the wavenumber of the medium that contains the source of incidence
#type2 refers to the type of incidence (plane or spherical)
#R refers to the radius of the spheres composing the cluster or the interval which the random stregnths are assigned
#type3 refers to the type of the assigned strengths: random, energy-related, volume-related, etc
#N1 refers to the number of integer qubits, N2 refers to the number of fractional qubits
#Returns: the quantum-obtained solution, the exact solution, the error between the quantum and the classical solution
#the locations of the scatterers and the vector containing the evaluations of the incident field on the scatterers' locations.
def Quantum_Foldy_Lax_solution_total(r, b, g1, g2, k, N1, N2,seed_sol=None):
    A = Foldy_Lax_QUBO(r,g1,g2,k)
    Sol, energy_sol, beta_sol= QUBO_solution(A,b,N1,N2,seed_sol)
    return np.array([Sol[i] for i in range(len(Sol))]), energy_sol,beta_sol,r,b

def Quantum_Foldy_Lax_solution_exact(r, b, g1, g2, k):
    A = Foldy_Lax_QUBO(r,g1,g2,k)
    x = np.linalg.solve(A,b)
    return np.array([x[i]+1j*x[i+int(len(x)/2)] for i in range(int(len(x)/2))])

def Quantum_Foldy_Lax_solution_real_imag(r, b, g1, g2, k, N1, N2, seed_re=None, seed_im=None):
    Msyn, ReG, ImG = Reduced_QUBO(r,g1,g2,k)
    Rb, Ib = Reduced_QUBO_vector(ReG,ImG,b)
    Rex, energy_re, beta_re = QUBO_solution(Msyn,Rb,N1,N2,seed_re)
    Imx, energy_im, beta_im = QUBO_solution(Msyn,Ib,N1,N2,seed_im)

    return np.array([Rex[i] for i in range(len(Rex))]), np.array([Imx[i] for i in range(len(Imx))]), energy_re,energy_im, beta_re,beta_im,r,b

#==========================INPUTS AND DATA STRUCTURES==========================#

u_len = 10
k=1.5#Eletric radius k_0a
a=np.array([-np.sqrt(3)/2,0,1/2])#Plane wave excitation
# We will store the average beta scalar or start-range value
solsa=np.zeros([10,100])#Fig 1-3
solsb=np.zeros([10,100])#Figs 1-3
errorR=np.zeros([10,100])#Figs 1-3
errorI=np.zeros([10,100])#Figs 1-3
avgRe=np.zeros(10)#Fig 1a
avgIm=np.zeros(10)#Fig 1a
stRe=np.zeros(10)#Fig 1b
stIm=np.zeros(10)#Fig 1b
Re18=np.zeros(100)#Fig 2a
Im18=np.zeros(100)#Fig 2a
bestRe=np.zeros(100)#Fig 2b
bestIm=np.zeros(100)#Fig 2b
energyR=np.zeros(100)#Fig 3, Table 2
energyI=np.zeros(100)#Fig 3, Table 2
betaR=np.zeros([100,2]) #Table 3
betaI=np.zeros([100,2]) #Table 3
sols1=np.zeros([10,100])#Figs 4a-4b
sols2=np.zeros([8,100])#Figs 4a-4b
sols3=np.zeros([5,100])#Figs 4a-4b
avg1=np.zeros([8])#Fig 4a
avg2=np.zeros([8])#Fig 4a
avg3=np.zeros([8])#Fig 4a
mins1=np.zeros([8])#Fig 4b
mins2=np.zeros([8])#Fig 4b
mins3=np.zeros([8])#Fig 4b
sols41=np.zeros([25,100])#Figs 4c-4d
sols42=np.zeros([20,100])#Figs 4c-4d
sols43=np.zeros([15,100])#Figs 4c-4d
avg41=np.zeros([8])#Fig 4c
avg42=np.zeros([8])#Fig 4c
avg43=np.zeros([8])#Fig 4c
mins41=np.zeros([8])#Fig 4d
mins42=np.zeros([8])#Fig 4d
mins43=np.zeros([8])#Fig 4d
sols4=np.zeros([10,100*3])#Fig 5a-5b
avg4=np.zeros([4,10])#Fig 5a
mins4=np.zeros([4,10])#Fig 5b
avg10q=np.zeros(100)#Fig 6a
avg13q=np.zeros(100)#Fig 6a
avg16q=np.zeros(100)#Fig 6a
mins10=np.zeros(100)#Fig 6b
mins13=np.zeros(100)#Fig 6b
mins16=np.zeros(100)#Fig 6b
avg8=np.zeros([10,6])#Fig 7a
mins8=np.zeros([10,6])#Fig 7b
sols9=np.zeros([5,100])#Fig 8a-8b
perc9A=np.zeros([5,100])#Fig 8a-8b
percsA=np.zeros([7,5])#p.Fig 8a-8b
sols10=np.zeros([10,100])#Fig 8c-8d
perc10A=np.zeros([5,100])#Fig 8c-8d
percsAA=np.zeros([7,5])#Fig 8c-8d
times_decoupled=np.zeros(7)# Fig 9, Table 4
times_coupled=np.zeros(7)# Fig 9, Table 4
sols11=np.zeros([10,100])#Fig 10a-10c
sols12=np.zeros([10,100])#Fig 10a-10c
avg11=np.zeros(10)#Fig 10a-10c
avg12=np.zeros(10)#Fig 10a-10c
sols13=np.zeros([10,100])#Fig 10b-10d
sols14=np.zeros([10,100])#Fig 10b-10d
avg13=np.zeros(10)#Fig 10b-10d
avg14=np.zeros(10)#Fig 10b-10d
sols15=np.zeros([10,100])#Fig 11a-11c
sols16=np.zeros([10,100])#Fig 11b-11d
perc9B=np.zeros([10,100])#Figs 11a-11c
perc10B=np.zeros([10,100])#Figs 11b-11d
variables=["$u_1$","$u_2$","$u_3$","$u_4$","$u_5$","$u_6$","$u_7$","$u_8$","$u_9$","$u_{10}$"]#Figs 1-2-3-5
qubits=np.array([10+m for m in range(1,9)])#Fig 4
simulations=np.linspace(1,100,100)#Figs 6-7
iters=np.array([50*k for k in range(1,7)])#Fig 8
qubitses=np.array([10+m for m in range(2,9)])#Fig 9
times_decoupled=np.zeros(7)
times_original=np.zeros(7)
conds=np.zeros(100)
condsSchur=np.zeros(100)
#=========================GEOMETRIES AND INCIDENT FIELDS========================#
np.random.seed(1331)
r=np.array([Scatterers(10,2,'sphere') for el in range(100)])
b=np.array([Incident(r[j],a,k,'plane') for j in range(100)])
r2=np.array([Scatterers(8,2,'sphere') for el in range(100)])# Figs 4a-4b
b2=np.array([Incident(r2[j],a,k,'plane') for j in range(100)])# Figs 4a-4b
r3=np.array([Scatterers(5,2,'sphere') for el in range(100)])# Figs 4a-4b
b3=np.array([Incident(r3[j],a,k,'plane') for j in range(100)])# Figs 4a-4b
r4=np.array([Scatterers(25,2,'sphere') for el in range(100)])# Figs 4d-4c
b4=np.array([Incident(r4[j],a,k,'plane') for j in range(100)])# Figs 4d-4c
r5=np.array([Scatterers(20,2,'sphere') for el in range(100)])# Figs 4d-4c
b5=np.array([Incident(r5[j],a,k,'plane') for j in range(100)])# Figs 4d-4c
r6=np.array([Scatterers(15,2,'sphere') for el in range(100)])# Figs 4d-4c
b6=np.array([Incident(r6[j],a,k,'plane') for j in range(100)])# Figs 4d-4c
R=0.001
g1=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[0] for j in range(100)])
g2=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[1] for j in range(100)])
g12=np.array([np.transpose(Scattering_Coefficients(len(b2[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4a-4b
g22=np.array([np.transpose(Scattering_Coefficients(len(b2[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4a-4b
g13=np.array([np.transpose(Scattering_Coefficients(len(b3[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4a-4b
g23=np.array([np.transpose(Scattering_Coefficients(len(b3[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4a-4b
g41=np.array([np.transpose(Scattering_Coefficients(len(b4[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g42=np.array([np.transpose(Scattering_Coefficients(len(b4[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c
g51=np.array([np.transpose(Scattering_Coefficients(len(b5[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g52=np.array([np.transpose(Scattering_Coefficients(len(b5[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c
g61=np.array([np.transpose(Scattering_Coefficients(len(b6[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g62=np.array([np.transpose(Scattering_Coefficients(len(b6[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c

#==================================FIGURES 1-3==================================#

et=time.time()
for j in range(100):
  # Quantum solution for each geometry/incidence configuration
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  # Energy and beta range storage
  energyR[j] = en_re
  energyI[j] = en_im
  betaR[j] = b_re
  betaI[j] = b_im
  # Computing instances
  for i in range(10):
    solsa[i][j]=SolutionR[i]
    solsb[i][j]=SolutionI[i]
    errorR[i][j]=np.linalg.norm(SolutionR[i]-x[i])#/np.linalg.norm(x[i]-b[j][i])
    errorI[i][j]=np.linalg.norm(SolutionI[i]-x[i+10])
    avgRe[i]=-np.log10(np.average((errorR)[i]))
    avgIm[i]=-np.log10(np.average((errorI)[i]))
    stRe[i]=-np.log10(np.std(errorR[i]))
    stIm[i]=-np.log10(np.std(errorI[i]))
    Re18[j]=-np.log10(np.average(np.transpose(errorR)[j]))
    Im18[j]=-np.log10(np.average(np.transpose(errorI)[j]))
    bestRe[j]=-np.log10(np.std(np.transpose(errorR)[j]))
    bestIm[j]=-np.log10(np.std(np.transpose(errorI)[j]))
st=time.time()

print(st-et)
print(energyR, energyI)
print(betaR,betaI)
print(r)

#Figure 1a
plt.scatter(variables,avgRe,color='b',label='real part')
plt.scatter(variables,avgIm,color='r',label='imaginary part')
plt.xlabel('Scattered fields',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#Figure 1b
plt.scatter(variables,stRe,color='b',label='real part')
plt.scatter(variables,stIm,color='r',label='imaginary part')
plt.xlabel('Scattered fields',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#Figure 2a
plt.scatter(simulations,Re18,color='b',label='real part')
plt.scatter(simulations,Im18,color='r',label='imaginary part')
plt.xlabel('Configurations',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#Figure 2b
plt.scatter(simulations,bestRe,color='b',label='real part')
plt.scatter(simulations,bestIm,color='r',label='imaginary part')
plt.xlabel('Scattered fields',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#Figure 3
geoms=np.linspace(1,100,100)
plt.plot(geoms,energyR,label='real part')
plt.plot(geoms,energyI,label='imaginary part')
plt.xlabel('Geometries',fontsize='18')
plt.ylabel('Energy',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(fontsize='14')
plt.grid(True)
plt.show()

#===================================FIGURE 4====================================#

# Figures 4a-4b
et6=time.time()
for m in range(1,9):
  for j in range(100):
    A1=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x1=np.linalg.solve(A1,b[j])
    A2=Foldy_Lax_QUBO(r2[j],g12[j],g22[j],k)
    x2=np.linalg.solve(A2,b2[j])
    A3=Foldy_Lax_QUBO(r3[j],g13[j],g23[j],k)
    x3=np.linalg.solve(A3,b3[j])
    res1 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR1, SolutionI1, en_re1, en_im1, b_re1, b_im1 = res1[0], res1[1], res1[2], res1[3], res1[4], res1[5]
    res2 = Quantum_Foldy_Lax_solution_real_imag(r2[j],b2[j],g12[j],g22[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR2, SolutionI2, en_re2, en_im2, b_re2, b_im2 = res2[0], res2[1], res2[2], res2[3], res2[4], res2[5]
    res3 = Quantum_Foldy_Lax_solution_real_imag(r3[j],b3[j],g13[j],g23[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR3, SolutionI3, en_re3, en_im3, b_re3, b_im3 = res3[0], res3[1], res3[2], res3[3], res3[4], res3[5]
    for i in range(10):
      sols1[i][j]=abs(SolutionR1[i]+1j*SolutionI1[i]-x1[i]-1j*x1[i+10])
    for ii in range(8):
      sols2[ii][j]=abs(SolutionR2[ii]+1j*SolutionI2[ii]-x2[ii]-1j*x2[ii+8])
    for iii in range(5):
      sols3[iii][j]=abs(SolutionR3[iii]+1j*SolutionI3[iii]-x3[iii]-1j*x3[iii+5])
    avg1[m-1]=-np.log10(np.average(sols1))
    mins1[m-1]=-np.log10(np.std(sols1))
    avg2[m-1]=-np.log10(np.average(sols2))
    mins2[m-1]=-np.log10(np.std(sols2))
    avg3[m-1]=-np.log10(np.average(sols3))
    mins3[m-1]=-np.log10(np.std(sols3))
st6=time.time()
print(st6-et6)

# Figure 4a

plt.scatter(qubits,avg3,color='b',label='5 scatterers',marker="o")
plt.scatter(qubits,avg2,color='r',label='8 scatterers',marker="x")
plt.scatter(qubits,avg1,color='orange',label='10 scatterers',marker="*")
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

# Figure 4b

plt.scatter(qubits,mins3,color='b',label='5 scatterers',marker="o")
plt.scatter(qubits,mins2,color='r',label='8 scatterers',marker="x")
plt.scatter(qubits,mins1,color='orange',label='10 scatterers',marker="*")
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

# Figures 4c-4d
et6=time.time()
for m in range(1,9):
  for j in range(100):
    A1=Foldy_Lax_QUBO(r4[j],g41[j],g42[j],k)
    x1=np.linalg.solve(A1,b4[j])
    A2=Foldy_Lax_QUBO(r5[j],g51[j],g52[j],k)
    x2=np.linalg.solve(A2,b5[j])
    A3=Foldy_Lax_QUBO(r6[j],g61[j],g62[j],k)
    x3=np.linalg.solve(A3,b6[j])
    res1 = Quantum_Foldy_Lax_solution_real_imag(r4[j],b4[j],g41[j],g42[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR1, SolutionI1, en_re1, en_im1, b_re1, b_im1 = res1[0], res1[1], res1[2], res1[3], res1[4], res1[5]
    res2 = Quantum_Foldy_Lax_solution_real_imag(r5[j],b5[j],g51[j],g52[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR2, SolutionI2, en_re2, en_im2, b_re2, b_im2 = res2[0], res2[1], res2[2], res2[3], res2[4], res2[5]
    res3 = Quantum_Foldy_Lax_solution_real_imag(r6[j],b6[j],g61[j],g62[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR3, SolutionI3, en_re3, en_im3, b_re3, b_im3 = res3[0], res3[1], res3[2], res3[3], res3[4], res3[5]
    for i in range(25):
      sols41[i][j]=abs(SolutionR1[i]+1j*SolutionI1[i]-x1[i]-1j*x1[i+10])
    for ii in range(20):
      sols42[ii][j]=abs(SolutionR2[ii]+1j*SolutionI2[ii]-x2[ii]-1j*x2[ii+8])
    for iii in range(15):
      sols43[iii][j]=abs(SolutionR3[iii]+1j*SolutionI3[iii]-x3[iii]-1j*x3[iii+5])
    avg41[m-1]=-np.log10(np.average(sols41))
    mins41[m-1]=-np.log10(np.std(sols41))
    avg42[m-1]=-np.log10(np.average(sols42))
    mins42[m-1]=-np.log10(np.std(sols42))
    avg43[m-1]=-np.log10(np.average(sols43))
    mins43[m-1]=-np.log10(np.std(sols43))
st6=time.time()
print(st6-et6)

# Figure 4c

plt.scatter(qubits,avg43,color='b',label='15 scatterers',marker="o")
plt.scatter(qubits,avg42,color='r',label='20 scatterers',marker="x")
plt.scatter(qubits,avg41,color='orange',label='25 scatterers',marker="*")
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

# Figure 4d

plt.scatter(qubits,mins43,color='b',label='15 scatterers',marker="o")
plt.scatter(qubits,mins42,color='r',label='20 scatterers',marker="x")
plt.scatter(qubits,mins41,color='orange',label='25 scatterers',marker="*")
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#===================================FIGURE 5====================================#

# Figures 5a-5b

et7=time.time()
for n in range(3,7):
  q=int(3*n+1+(n-1)//3)
  for j in range(100):
    A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x=np.linalg.solve(A,b[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,q,seed_re=1331, seed_im=1331)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
    for i in range(10):
      sols4[i][j]=abs(np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-b[j][i]-1j*b[j][i+10])-np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10]))
      avg4[n-3][i]=-np.log10(np.average(sols4[i,:j+1]))
      mins4[n-3][i]=-np.log10(np.std(sols4[i,:j+1]))
st7=time.time()
print(st7-et7)

# Figure 5a

plt.scatter(variables,avg4[0],label='$n=3$')
plt.scatter(variables,avg4[1],label='$n=4$')
plt.scatter(variables,avg4[2],label='$n=5$')
plt.scatter(variables,avg4[3],label='$n=6$')
plt.xlabel('Scattered field',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

# Figure 5b

plt.scatter(variables,mins4[0],label='$n=3$')
plt.scatter(variables,mins4[1],label='$n=4$')
plt.scatter(variables,mins4[2],label='$n=5$')
plt.scatter(variables,mins4[3],label='$n=6$')
plt.xlabel('Scattered field',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#====================================FIGURE 6===================================#

et8=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res10 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10,seed_re=1331, seed_im=1331)
  SolutionR10, SolutionI10, en_re10, en_im10, b_re10, b_im10 = res10[0], res10[1], res10[2], res10[3], res10[4], res10[5]
  res13 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,13,seed_re=1331, seed_im=1331)
  SolutionR13, SolutionI13, en_re13, en_im13, b_re13, b_im16 = res13[0], res13[1], res13[2], res13[3], res13[4], res13[5]
  res16 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,16,seed_re=1331, seed_im=1331)
  SolutionR16, SolutionI16, en_re16, en_im16, b_re13, b_im16 = res16[0], res16[1], res16[2], res16[3], res16[4], res16[5]
  avg10q[j]=-np.log10(np.average(np.array([abs(SolutionR10[i]+1j*SolutionI10[i]-x[i]-1j*x[i+10]) for i in range(10)])))
  avg13q[j]=-np.log10(np.average(np.array([abs(SolutionR13[i]+1j*SolutionI13[i]-x[i]-1j*x[i+10]) for i in range(10)])))
  avg16q[j]=-np.log10(np.average(np.array([abs(SolutionR16[i]+1j*SolutionI16[i]-x[i]-1j*x[i+10]) for i in range(10)])))
  mins10[j]=-np.log10(np.std(np.array([abs(SolutionR10[i]+1j*SolutionI10[i]-x[i]-1j*x[i+10]) for i in range(10)])))
  mins13[j]=-np.log10(np.std(np.array([abs(SolutionR13[i]+1j*SolutionI13[i]-x[i]-1j*x[i+10]) for i in range(10)])))
  mins16[j]=-np.log10(np.std(np.array([abs(SolutionR16[i]+1j*SolutionI16[i]-x[i]-1j*x[i+10]) for i in range(10)])))
st8=time.time()
print(st8-et8)

# Figure 6a

plt.scatter(simulations,avg10q,color='b',label='10 qubits')
plt.scatter(simulations,avg13q,color='r',label='13 qubits')
plt.scatter(simulations,avg16q,color='orange',label='16 qubits')
plt.xlabel('Configurations',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

# Figure 6b

plt.scatter(simulations,mins10,color='b',label='10 qubits')
plt.scatter(simulations,mins13,color='r',label='13 qubits')
plt.scatter(simulations,mins16,color='orange',label='16 qubits')
plt.xlabel('Configurations',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#====================================FIGURE 7====================================#

# Figure 7

et9=time.time()
for k_val in range(1,7):
  np.random.seed(1331)
  sols=np.zeros([50*k_val,10])
  for j in range(50*k_val):
    r=np.array([Scatterers(10,2,'sphere') for el in range(50*k_val)])
    b=np.array([Incident(r[j],a,k,'plane') for j in range(50*k_val)])
    g1=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[0] for j in range(50*k_val)])
    g2=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[1] for j in range(50*k_val)])
    A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x=np.linalg.solve(A,b[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
    for i in range(10):
      sols[j][i]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
  for i in range(10):
    avg8[i][k_val-1]=-np.log10(np.average(sols[:, i]))
    mins8[i][k_val-1]=-np.log10(np.std(sols[:, i]))
st9=time.time()
print(st9-et9)
# Figure 7a-7b (for 7b we set num_reads=3 in QUBO_Solution)
plt.scatter(iters,avg8[0],label='$u_1$')
plt.scatter(iters,avg8[1],label='$u_2$')
plt.scatter(iters,avg8[2],label='$u_3$')
plt.scatter(iters,avg8[3],label='$u_4$')
plt.scatter(iters,avg8[4],label='$u_5$')
plt.scatter(iters,avg8[5],label='$u_6$')
plt.scatter(iters,avg8[6],label='$u_7$')
plt.scatter(iters,avg8[7],label='$u_8$')
plt.scatter(iters,avg8[8],label='$u_9$')
plt.scatter(iters,avg8[9],label='$u_{10}$')
plt.xlabel('Configurations',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#=================================FIGURE 8======================================#

# Upper panels for 5 scatterers

et8=time.time()
for m in range(2,9):
  for j in range(100):
    A=Foldy_Lax_QUBO(r3[j],g13[j],g23[j],k)
    x=np.linalg.solve(A,b3[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r3[j],b3[j],g13[j],g23[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
    for i in range(5):

      #Figures 8a
      sols9[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+5])

      #Figures 8b
      #sols9[i][j]=np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+5])/np.linalg.norm(x[i]+1j*x[i+5]-b3[j][i]-1j*b3[j][i+5])

      #Figure 8a
      if sols9[i][j]<5*10**(-5):
        perc9A[i][j]=1

      #Figures 8b
      #if sols9[i][j]<10**(-3):
       # perc9A[i][j]=1
      else:
        continue
      percsA[m-2][i]=np.average(perc9A[i])
st8=time.time()
print(st8-et8)
plt.scatter(qubitses,np.transpose(percsA)[0],color='b',label='$u_1$')
plt.scatter(qubitses,np.transpose(percsA)[1],color='r',label='$u_2$')
plt.scatter(qubitses,np.transpose(percsA)[2],color='cyan',label='$u_3$')
plt.scatter(qubitses,np.transpose(percsA)[3],color='purple',label='$u_4$')
plt.scatter(qubitses,np.transpose(percsA)[4],color='orange',label='$u_5$')
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Below treshold ratio',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', fontsize='14')
plt.grid()
plt.show()

# Upper panels for 10 scatterers
g1=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[0] for j in range(100)])
g2=np.array([np.transpose(Scattering_Coefficients(len(b[j]),'spheres',k*R))[1] for j in range(100)])

et11=time.time()
for m in range(2,9):
  for j in range(100):
    A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x=np.linalg.solve(A,b[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
    for i in range(10):
      #Figures 8c
      sols10[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])

      #Figures 8d
      #sols10[i][j]=np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])/np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10])

      #Figure 8c
      if sols10[i][j]<5*10**(-5):
        perc10A[i][j]=1

      #Figures 8d
      #if sols10[i][j]<10**(-3):
       # perc10A[i][j]=1
      else:
        continue
      percsAA[m-2][i]=np.average(perc10A[i])
st11=time.time()
print(st11-et11)
plt.scatter(qubitses,np.transpose(percsAA)[0],color='b',label='$u_1$')
plt.scatter(qubitses,np.transpose(percsAA)[1],color='r',label='$u_2$')
plt.scatter(qubitses,np.transpose(percsAA)[2],color='cyan',label='$u_3$')
plt.scatter(qubitses,np.transpose(percsAA)[3],color='purple',label='$u_4$')
plt.scatter(qubitses,np.transpose(percsAA)[4],color='orange',label='$u_5$')
plt.scatter(qubitses,np.transpose(percsAA)[5],color='b',marker='*',label='$u_6$')
plt.scatter(qubitses,np.transpose(percsAA)[6],color='r',marker='*',label='$u_7$')
plt.scatter(qubitses,np.transpose(percsAA)[7],color='cyan',marker='*',label='$u_8$')
plt.scatter(qubitses,np.transpose(percsAA)[8],color='purple',marker='*',label='$u_9$')
plt.scatter(qubitses,np.transpose(percsAA)[9],color='orange',marker='*',label='$u_{10}$')
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Below treshold ratio',fontsize='18')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', fontsize='14')
plt.grid()
plt.show()

#===================================FIGURE 9====================================#

# Figure 9, Table 4
# Changing num_reads from 3 to 6, produces the corresponding timestamps.
for m in range(2,9):
  et_decoupled=time.time()
  for j in range(100):
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_re=1331, seed_im=1331)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  st_decoupled=time.time()
  times_decoupled[m-2]=st_decoupled-et_decoupled
print(times_decoupled)

for m in range(2,9):
  et_coupled=time.time()
  for j in range(100):
    res1 = Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_sol=1331)
    Solution1, en_re1, b_re1= res1[0], res1[1], res1[2]
  st_coupled=time.time()
  times_original[m-2]=st_coupled-et_coupled
print(times_original)

#===================================FIGURE 10===================================#

#Figures 10a-10b are produced by setting num_reads=3 in QUBO_solution,
# while 10c-10d are produced by setting num_reads=6 in QUBO_solution

# Figure 10a/10c - 16 fractional qubits

et13=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,16,seed_re=1331, seed_im=1331)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,16,seed_sol=1331)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols11[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
    avg11[i]=-np.log10(np.average(sols1[i]))
    sols12[i][j]=abs(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])
    avg12[i]=-np.log10(np.average(sols2[i]))
st13=time.time()
print(st13-et13)
plt.scatter(variables,avg11,color='b',label='decoupled system')
plt.scatter(variables,avg12,color='r',label='original system')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Average error',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

# Figure 10b/10d - 18 fractional qubits

et14=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,18,seed_sol=1331)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols13[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
    avg13[i]=-np.log10(np.average(sols1[i]))
    sols14[i][j]=abs(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])
    avg14[i]=-np.log10(np.average(sols2[i]))
st14=time.time()
print(st14-et14)
plt.scatter(variables,avg13,color='b',label='decoupled system')
plt.scatter(variables,avg14,color='r',label='original system')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Average error',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

#===================================FIGURE 11===================================#

# Figures 11b-11d are produced by setting in res, res1 18 instead of 16
# Figures 11a-11c are produced by setting num_reads=6 in QUBO_Solution

# Figure 11a - 11c
et14=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,16,seed_re=1331, seed_im=1331)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,16,seed_sol=1331)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols15[i][j]=np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])/np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10])
    sols16[i][j]=np.linalg.norm(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])/np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10])
    if sols15[i][j]<10**(-3):
      perc9B[i][j]=1
    else:
      continue
    if sols16[i][j]<10**(-3):
      perc10B[i][j]=1
    else:
      continue
percsB1=np.mean(perc9B,axis=1)
percsB2=np.mean(perc10B,axis=1)
st14=time.time()
print(st14-et14)
plt.scatter(variables,percsB1,color='b',label='decoupled')
plt.scatter(variables,percsB2,color='r',label='coupled')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Success probability',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

#===================================TABLE 5=====================================#

for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  B=Reduced_QUBO (r[j],g1[j],g2[j],k)[0]
  conds[j]=np.linalg.cond(A)
  condsSchur[j]=np.linalg.cond(B)

print(conds, condsSchur)
