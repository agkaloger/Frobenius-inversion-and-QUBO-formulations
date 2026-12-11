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
        A[i+len(R)][j+len(R)]=1
      else:
        ReG[i][j]=-(g1[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)-g2[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
        ImG[i][j]=-(g1[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)+g2[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
        #G[i][j]=ReG[i][j]+1j*ImG[i][j]
        A[i][j]=ReG[i][j]
        A[i][j+len(R)]=-ImG[i][j]
        A[i+len(R)][j]=ImG[i][j]
        A[i+len(R)][j+len(R)]=ReG[i][j]
  return A

def Foldy_Lax_QUBO_Real(R,g1,g2,k):
  ReG=np.zeros([len(R),len(R)])
  for i in range(len(R)):
    for j in range(len(R)):
      if i==j:
        ReG[i][j]=1
      else:
        ReG[i][j]=-(g1[j]*scipy.special.spherical_jn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False)-g2[j]*scipy.special.spherical_yn(0,k*np.linalg.norm(R[i]-R[j]),derivative=False))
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

def QUBO_solution(A, b, N1, N2, seed=None, num_reads=None):
    q, QQ = QUBO_Matrix(A, b, N1, N2)
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample_qubo(QQ, num_reads=num_reads, seed=seed)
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
  Ib=-(np.dot(np.matmul(Y,np.linalg.inv(X)),Reb)-Imb)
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
def Quantum_Foldy_Lax_solution_total(r, b, g1, g2, k, N1, N2,seed_sol=None,reads=None):
    A = Foldy_Lax_QUBO(r,g1,g2,k)
    Sol, energy_sol, beta_sol= QUBO_solution(A,b,N1,N2,seed_sol,reads)
    return np.array([Sol[i] for i in range(len(Sol))]), energy_sol,beta_sol,r,b

def Quantum_Foldy_Lax_solution_exact(r, b, g1, g2, k):
    A = Foldy_Lax_QUBO(r,g1,g2,k)
    x = np.linalg.solve(A,b)
    return np.array([x[i]+1j*x[i+int(len(x)/2)] for i in range(int(len(x)/2))])

def Quantum_Foldy_Lax_solution_real_imag(r, b, g1, g2, k, N1, N2, seed_re=None, seed_im=None,reads=None):
    Msyn, ReG, ImG = Reduced_QUBO(r,g1,g2,k)
    Rb, Ib = Reduced_QUBO_vector(ReG,ImG,b)
    Rex, energy_re, beta_re = QUBO_solution(Msyn,Rb,N1,N2,seed_re,reads)
    Imx, energy_im, beta_im = QUBO_solution(Msyn,Ib,N1,N2,seed_im,reads)

    return np.array([Rex[i] for i in range(len(Rex))]), np.array([Imx[i] for i in range(len(Imx))]), energy_re,energy_im, beta_re,beta_im,r,b

#==========================INPUTS AND DATA STRUCTURES==========================#

u_len = 10
k=1.5#Eletric radius k_0a
a=np.array([-np.sqrt(3)/2,0,1/2])#Plane wave excitation
kk=0.001
Nos=[4,10,25,100]#Table 1
taus=[2,5,10,20]#Table 1
direct=np.zeros([4,4])#Table 1
approx=np.zeros([4,4])#Table 1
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
perc10A=np.zeros([10,100])#Fig 8c-8d
percsAA=np.zeros([7,10])#Fig 8c-8d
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
times_decoupled_8=np.zeros(7)
times_original_8=np.zeros(7)
times_decoupled_5=np.zeros(7)
times_original_5=np.zeros(7)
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
g21=np.array([np.transpose(Scattering_Coefficients(len(b2[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4a-4b
g22=np.array([np.transpose(Scattering_Coefficients(len(b2[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4a-4b
g31=np.array([np.transpose(Scattering_Coefficients(len(b3[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4a-4b
g32=np.array([np.transpose(Scattering_Coefficients(len(b3[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4a-4b
g41=np.array([np.transpose(Scattering_Coefficients(len(b4[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g42=np.array([np.transpose(Scattering_Coefficients(len(b4[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c
g51=np.array([np.transpose(Scattering_Coefficients(len(b5[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g52=np.array([np.transpose(Scattering_Coefficients(len(b5[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c
g61=np.array([np.transpose(Scattering_Coefficients(len(b6[j]),'spheres',k*R))[0] for j in range(100)])# Figs 4d-4c
g62=np.array([np.transpose(Scattering_Coefficients(len(b6[j]),'spheres',k*R))[1] for j in range(100)])# Figs 4d-4c

#====================================TABLE 1====================================#

for t in range(4):
  f1=scipy.special.spherical_jn(0,k)*math.cos(kk*(taus[t]-1))/taus[t]
  f2=scipy.special.spherical_jn(0,k)*math.sin(kk*(taus[t]-1))/taus[t]
  for N in range(4):
    denom=(1-f1)*(1+(Nos[N]-1)*f1)
    alpha=1+((Nos[N]-1)*f2**2)/denom
    beta=f1+(f2**2*(Nos[N]-2-(Nos[N]-1)*f1))/denom
    alef=abs(alpha+beta*(Nos[N]-1))/abs(alpha-beta)
    direct[t][N]=max(alef,1/alef)#Direct computation eq.~(73)
    approx[t][N]=(taus[t]-1+Nos[N])/(taus[t]-1)#Approximation eq.~(86)
print(approx,direct)

#==================================FIGURES 1-3==================================#

et=time.time()
for j in range(100):
  # Quantum solution for each geometry/incidence configuration
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331,reads=8)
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
    errorI[i][j]=np.linalg.norm(SolutionI[i]-x[i+10])#/np.linalg.norm(x[i+10]-b[j][i+10])
avgRe=-np.log10(np.average(errorR, axis=1))
avgIm=-np.log10(np.average(errorI, axis=1))
stRe=-np.log10(np.std(errorR, axis=1))
stIm=-np.log10(np.std(errorI, axis=1))
Re18=-np.log10(np.average(errorR, axis=0))
Im18=-np.log10(np.average(errorI, axis=0))
bestRe=-np.log10(np.std(errorR, axis=0))
bestIm=-np.log10(np.std(errorI, axis=0))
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
plt.title('Average', fontsize='14')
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
plt.title('Standard deviation', fontsize='14')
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
plt.title('Average', fontsize='14')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#Figure 2b
plt.scatter(simulations,bestRe,color='b',label='real part')
plt.scatter(simulations,bestIm,color='r',label='imaginary part')
plt.xlabel('Configurations',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.title('Standard deviation', fontsize='14')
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
  sols1=np.zeros([10,100])
  sols2=np.zeros([8,100])
  sols3=np.zeros([5,100])
  for j in range(100):
    A1=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x1=np.linalg.solve(A1,b[j])
    A2=Foldy_Lax_QUBO(r2[j],g21[j],g22[j],k)
    x2=np.linalg.solve(A2,b2[j])
    A3=Foldy_Lax_QUBO(r3[j],g31[j],g32[j],k)
    x3=np.linalg.solve(A3,b3[j])
    res1 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
    SolutionR1, SolutionI1 = res1[0], res1[1]
    res2 = Quantum_Foldy_Lax_solution_real_imag(r2[j],b2[j],g21[j],g22[j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
    SolutionR2, SolutionI2 = res2[0], res2[1]
    res3 = Quantum_Foldy_Lax_solution_real_imag(r3[j],b3[j],g31[j],g32[j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
    SolutionR3, SolutionI3 = res3[0], res3[1]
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
plt.title('Average', fontsize='14')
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
plt.title('Standard deviation', fontsize='14')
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
  sols4=np.zeros([10,100])
  for j in range(100):
    A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x=np.linalg.solve(A,b[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,q,seed_re=1331, seed_im=1331,reads=8)
    SolutionR, SolutionI = res[0], res[1]
    for i in range(10):
      sols4[i][j]=np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
    avg4[n-3]=-np.log10(np.average(sols4, axis=1))
    mins4[n-3]=-np.log10(np.std(sols4, axis=1))
st7=time.time()
print(st7-et7)

# Figure 5a

plt.scatter(variables,avg4[0],label='$n=3$')
plt.scatter(variables,avg4[1],label='$n=4$')
plt.scatter(variables,avg4[2],label='$n=5$')
plt.scatter(variables,avg4[3],label='$n=6$')
plt.xlabel('Scattered field',fontsize='18')
plt.ylabel('Order of Precision',fontsize='18')
plt.title('Average', fontsize='14')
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
plt.title('Standard deviation', fontsize='14')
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
  res10 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10,seed_re=1331, seed_im=1331,reads=8)
  SolutionR10, SolutionI10, en_re10, en_im10, b_re10, b_im10 = res10[0], res10[1], res10[2], res10[3], res10[4], res10[5]
  res13 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,13,seed_re=1331, seed_im=1331,reads=8)
  SolutionR13, SolutionI13, en_re13, en_im13, b_re13, b_im16 = res13[0], res13[1], res13[2], res13[3], res13[4], res13[5]
  res16 = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,16,seed_re=1331, seed_im=1331,reads=8)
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
plt.title('Average', fontsize='14')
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
plt.title('Standard deviation', fontsize='14')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#====================================FIGURE 7====================================#

# Figure 7

et9=time.time()
np.random.seed(1331)
rf7=np.array([Scatterers(10,2,'sphere') for _ in range(300)])
bf7=np.array([Incident(rf7[j],a,k,'plane') for j in range(300)])
g1f7=np.array([Scattering_Coefficients(10,'spheres',k*R)[:, 0] for _ in range(300)])
g2f7=np.array([Scattering_Coefficients(10,'spheres',k*R)[:, 1] for _ in range(300)])
for k_val in range(1,7):
  sols=np.zeros([50*k_val,10])
  for j in range(50*k_val):
    A=Foldy_Lax_QUBO(rf7[j],g1f7[j],g2f7[j],k)
    x=np.linalg.solve(A,bf7[j])
    res = Quantum_Foldy_Lax_solution_real_imag(rf7[j],bf7[j],g1f7[j],g2f7[j],k,1,18,seed_re=1331, seed_im=1331,reads=8)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
    sols[j]=abs(SolutionR+1j*SolutionI-x[:10]-1j*x[10:])
  avg8[:,k_val-1]=-np.log10(np.average(sols, axis=0))
st9=time.time()
print(st9-et9)
# Figure 7a-7b (for 7b we set num_reads=5)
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
plt.title('8 reads', fontsize='14')
#plt.title('5 reads', fontsize='14')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', ncols=2, fontsize='14')
plt.grid()
plt.show()

#=================================FIGURE 8======================================#

# Upper panels for 5 scatterers

et8=time.time()
for m in range(2,9):
  perc9A=np.zeros([5,100])
  for j in range(100):
    A=Foldy_Lax_QUBO(r3[j],g31[j],g32[j],k)
    x=np.linalg.solve(A,b3[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r3[j],b3[j],g31[j],g32[j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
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
      #if sols9[i][j]<2*10**(-2):
       # perc9A[i][j]=1
      else:
        continue
  percsA[m-2]=np.average(perc9A,axis=1)
st8=time.time()
print(st8-et8)
plt.scatter(qubitses,np.transpose(percsA)[0],color='b',label='$u_1$')
plt.scatter(qubitses,np.transpose(percsA)[1],color='r',label='$u_2$')
plt.scatter(qubitses,np.transpose(percsA)[2],color='cyan',label='$u_3$')
plt.scatter(qubitses,np.transpose(percsA)[3],color='purple',label='$u_4$')
plt.scatter(qubitses,np.transpose(percsA)[4],color='orange',label='$u_5$')
plt.xlabel('Fractional qubits',fontsize='18')
plt.ylabel('Success probability',fontsize='18')
plt.title('Absolute error - 5 scatterers', fontsize='14')
#plt.title('Relative error - 5 scatterers', fontsize='14')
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
  perc10A=np.zeros([10,100])
  for j in range(100):
    A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
    x=np.linalg.solve(A,b[j])
    res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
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
      #if sols10[i][j]<2*10**(-2):
       # perc10A[i][j]=1
      else:
        continue
  percsAA[m-2]=np.average(perc10A,axis=1)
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
plt.ylabel('Success probability',fontsize='18')
plt.title('Absolute error - 10 scatterers', fontsize='14')
#plt.title('Relative error - 10 scatterers', fontsize='14')
plt.xticks(fontsize='15')
plt.yticks(fontsize='15')
plt.legend(loc='best', fontsize='14')
plt.grid()
plt.show()

#===================================FIGURE 9====================================#

# Figure 9a, Table 4

for m in range(2,9):
  et_decoupled_8=time.time()
  for j in range(10):
    res = Quantum_Foldy_Lax_solution_real_imag(r[10*j],b[10*j],g1[10*j],g2[10*j],k,1,10+m,seed_re=1331, seed_im=1331,reads=8)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  st_decoupled_8=time.time()
  times_decoupled_8[m-2]=(st_decoupled_8-et_decoupled_8)/10

for m in range(2,9):
  et_coupled_8=time.time()
  for j in range(10):
    res1 = Quantum_Foldy_Lax_solution_total(r[10*j],b[10*j],g1[10*j],g2[10*j],k,1,10+m,seed_sol=1331,reads=8)
    Solution1, en_re1, b_re1= res1[0], res1[1], res1[2]
  st_coupled_8=time.time()
  times_original_8[m-2]=(st_coupled_8-et_coupled_8)/10

for m in range(2,9):
  et_decoupled_5=time.time()
  for j in range(10):
    res = Quantum_Foldy_Lax_solution_real_imag(r[10*j],b[10*j],g1[10*j],g2[10*j],k,1,10+m,seed_re=1331, seed_im=1331,reads=5)
    SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  st_decoupled_5=time.time()
  times_decoupled_5[m-2]=(st_decoupled_5-et_decoupled_5)/10

for m in range(2,9):
  et_coupled_5=time.time()
  for j in range(10):
    res1 = Quantum_Foldy_Lax_solution_total(r[10*j],b[10*j],g1[10*j],g2[10*j],k,1,10+m,seed_sol=1331,reads=5)
    Solution1, en_re1, b_re1= res1[0], res1[1], res1[2]
  st_coupled_5=time.time()
  times_original_5[m-2]=(st_coupled_5-et_coupled_5)/10

ms=np.linspace(12,18,7)
plt.plot(ms,times_decoupled_5,color='b',label='decoupled system - 5 reads')
plt.plot(ms,times_decoupled_8,color='b',linestyle='dashed',label='decoupled system - 8 reads')
plt.plot(ms,times_original_5,color='r',label='original system - 5 reads')
plt.plot(ms,times_original_8,color='r',linestyle='dashed',label='original system - 8 reads')
plt.xlabel('Number of qubits',fontsize='14')
plt.ylabel('Time (s) per configuration',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='12')
plt.show()

#Table 4
print(times_decoupled_5)#Decoupled 5 reads
print(times_original_5)#Original 5 reads
print(times_decoupled_8)#Decoupled 8 reads
print(times_original_8)#Original 8 reads
print(1-times_decoupled_8/times_original_8)#8 reads speedup
print(1-times_decoupled_5/times_original_5)#5 reads speedup

# Figure 9b, Table 5

geom5=np.array([r3[10*j] for j in range(10)])
geom10=np.array([r[10*j] for j in range(10)])
geom15=np.array([r6[10*j] for j in range(10)])
geom20=np.array([r5[10*j] for j in range(10)])
geom25=np.array([r4[10*j] for j in range(10)])
Incident5=np.array([b3[10*j] for j in range(10)])
Incident10=np.array([b[10*j] for j in range(10)])
Incident15=np.array([b6[10*j] for j in range(10)])
Incident20=np.array([b5[10*j] for j in range(10)])
Incident25=np.array([b4[10*j] for j in range(10)])
GG51=np.array([g31[10*j] for j in range(10)])
GG52=np.array([g32[10*j] for j in range(10)])
GG101=np.array([g1[10*j] for j in range(10)])
GG102=np.array([g2[10*j] for j in range(10)])
GG151=np.array([g61[10*j] for j in range(10)])
GG152=np.array([g62[10*j] for j in range(10)])
GG201=np.array([g51[10*j] for j in range(10)])
GG202=np.array([g52[10*j] for j in range(10)])
GG251=np.array([g41[10*j] for j in range(10)])
GG252=np.array([g42[10*j] for j in range(10)])
Geoms=[geom5, geom10, geom15, geom20, geom25]
Incidents=[Incident5, Incident10, Incident15, Incident20, Incident25]
GG1s=[GG51, GG101, GG151, GG201, GG251]
GG2s=[GG52, GG102, GG152, GG202, GG252]
times_decoupled_5=np.zeros(5)
times_decoupled_8=np.zeros(5)
times_original_5=np.zeros(5)
times_original_8=np.zeros(5)
for p in range(5):
  et_decoupled_5=time.time()
  for jj in range(10):
    res1 = Quantum_Foldy_Lax_solution_real_imag(Geoms[p][jj],Incidents[p][jj],GG1s[p][jj],GG2s[p][jj],k,1,18,seed_re=1331,seed_im=1331,reads=5)
    Solution1= res1[0]+1j*res1[1]
  st_decoupled_5=time.time()
  times_decoupled_5[p]=(st_decoupled_5-et_decoupled_5)/10
for p in range(5):
  et_decoupled_8=time.time()
  for jj in range(10):
    res2 = Quantum_Foldy_Lax_solution_real_imag(Geoms[p][jj],Incidents[p][jj],GG1s[p][jj],GG2s[p][jj],k,1,18,seed_re=1331,seed_im=1331,reads=8)
    Solution2= res2[0]+1j*res2[1]
  st_decoupled_8=time.time()
  times_decoupled_8[p]=(st_decoupled_8-et_decoupled_8)/10
for p in range(5):
  et_coupled_5=time.time()
  for jj in range(10):
    res3 = Quantum_Foldy_Lax_solution_total(Geoms[p][jj],Incidents[p][jj],GG1s[p][jj],GG2s[p][jj],k,1,18,seed_sol=1331,reads=5)
    Solution3= res3[0]
  st_coupled_5=time.time()
  times_original_5[p]=(st_coupled_5-et_coupled_5)/10
for p in range(5):
  et_coupled_8=time.time()
  for jj in range(10):
    res4 = Quantum_Foldy_Lax_solution_total(Geoms[p][jj],Incidents[p][jj],GG1s[p][jj],GG2s[p][jj],k,1,18,seed_sol=1331,reads=8)
    Solution4= res4[0]
  st_coupled_8=time.time()
  times_original_8[p]=(st_coupled_8-et_coupled_8)/10

scatterers=np.array([5, 10, 15, 20, 25])
plt.plot(scatterers, times_decoupled_5,color='b',label='decoupled system - 5 reads')
plt.plot(scatterers, times_decoupled_8,color='b',linestyle='dashed',label='decoupled system - 8 reads')
plt.plot(scatterers, times_original_5,color='r',label='original system - 5 reads')
plt.plot(scatterers, times_original_8,color='r',linestyle='dashed',label='original system - 8 reads')
plt.xlabel('Number of scatterers',fontsize='14')
plt.ylabel('Time (s) per configuration',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='12')
plt.show()

#Table 5

print(times_decoupled_5)#Decoupled 5 reads
print(times_decoupled_8)#Decoupled 8 reads
print(times_original_5)#Original 5 reads
print(times_original_8)#Original 8 reads
print(1-times_decoupled_8/times_original_8)#8 reads speedup
print(1-times_decoupled_5/times_original_5)#5 reads speedup

#===================================FIGURE 10===================================#

# Figure 10c
# Figure 10a is produced by setting reads=5

et13=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,16,seed_re=1331, seed_im=1331,reads=8)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,16,seed_sol=1331,reads=8)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols11[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
    avg11[i]=-np.log10(np.average(sols11[i]))
    sols12[i][j]=abs(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])
    avg12[i]=-np.log10(np.average(sols12[i]))
st13=time.time()
print(st13-et13)
plt.scatter(variables,avg11,color='b',label='decoupled system')
plt.scatter(variables,avg12,color='r',label='original system')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Order of Precision',fontsize='14')
plt.title('F=16, reads=8',fontsize='14')
# plt.title('F=16, reads=5',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

# Figure 10d - 18 fractional qubits
# Figure 10b is produced by setting reads=5

et14=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331,reads=8)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,18,seed_sol=1331,reads=8)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols13[i][j]=abs(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])
    avg13[i]=-np.log10(np.average(sols13[i]))
    sols14[i][j]=abs(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])
    avg14[i]=-np.log10(np.average(sols14[i]))
st14=time.time()
print(st14-et14)
plt.scatter(variables,avg13,color='b',label='decoupled system')
plt.scatter(variables,avg14,color='r',label='original system')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Order of Precision',fontsize='14')
plt.title('F=18, reads=8',fontsize='14')
# plt.title('F=18, reads=5',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

#===================================FIGURE 11===================================#

# Figure 11a is produced by setting in res, res1 16 instead of 18 and by setting reads=5
# Figure 11b is produced by setting reads=5
# Figure 11c is produced by setting in res, res1 16 instead of 18

# Figure 11d
et14=time.time()
for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  res = Quantum_Foldy_Lax_solution_real_imag(r[j],b[j],g1[j],g2[j],k,1,18,seed_re=1331, seed_im=1331,reads=8)
  SolutionR, SolutionI, en_re, en_im, b_re, b_im = res[0], res[1], res[2], res[3], res[4], res[5]
  res1=Quantum_Foldy_Lax_solution_total(r[j],b[j],g1[j],g2[j],k,1,18,seed_sol=1331,reads=8)
  Solution, en_sol, b_sol = res1[0], res1[1], res1[2]
  for i in range(10):
    sols15[i][j]=np.linalg.norm(SolutionR[i]+1j*SolutionI[i]-x[i]-1j*x[i+10])/np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10])
    sols16[i][j]=np.linalg.norm(Solution[i]+1j*Solution[i+10]-x[i]-1j*x[i+10])/np.linalg.norm(x[i]+1j*x[i+10]-b[j][i]-1j*b[j][i+10])
    if sols15[i][j]<2*10**(-2):
      perc9B[i][j]=1
    if sols16[i][j]<2*10**(-2):
      perc10B[i][j]=1
percsB1=np.mean(perc9B,axis=1)
percsB2=np.mean(perc10B,axis=1)
st14=time.time()
print(st14-et14)
plt.scatter(variables,percsB1,color='b',label='decoupled system')
plt.scatter(variables,percsB2,color='r',label='original system')
plt.xticks(fontsize='14')
plt.yticks(fontsize='14')
plt.xlabel('Scattered field',fontsize='14')
plt.ylabel('Success probability',fontsize='14')
plt.title('F=18, reads=8',fontsize='14')
# plt.title('F=18, reads=5',fontsize='14')
# plt.title('F=16, reads=8',fontsize='14')
# plt.title('F=16, reads=5',fontsize='14')
plt.grid(True)
plt.legend(loc='best',fontsize='14')
plt.show()

#===================================TABLE 6=====================================#

for j in range(100):
  A=Foldy_Lax_QUBO(r[j],g1[j],g2[j],k)
  x=np.linalg.solve(A,b[j])
  B=Reduced_QUBO (r[j],g1[j],g2[j],k)[0]
  conds[j]=np.linalg.cond(A)
  condsSchur[j]=np.linalg.cond(B)

print(conds, condsSchur)
