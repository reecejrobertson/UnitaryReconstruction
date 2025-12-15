#!/usr/bin/env python
# coding: utf-8

# In[120]:


import sys
from qutip import *
import os
import numpy as np
import weylchamber as wc
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
import math
import qiskit
from scipy.optimize import minimize
from scipy.linalg import expm
from scipy.linalg import logm


# In[121]:


tlist = np.linspace(0,1,10)


# # 0. Preliminaries 

# ## 0.1 General functions

# In[122]:


def s(Mat):
    return np.shape(Mat)

def p(*arg):
    print(arg)   

def r(*arg):
    decimal_prec = 3
    if isinstance(arg[0],Qobj):
        return Qobj(np.round(arg,decimal_prec)[0])
    return np.round(arg,decimal_prec)

def Krondelta(j, k):
    return 1.0 if j == k else 0

def phase_func(angle):
    return np.exp(1j*angle*np.pi)
        
def find_H(U):   # Find a Hamiltonian that generates the desired U
    H = -logm(U)/1j

    prec = 1e-8
    if np.max(np.array(expm(-1j*H) - U)) < prec:
        return Qobj(H)

def check_unitary(U):
    return np.allclose(np.eye(U.shape[0]), np.array(U.dag()* U),atol= 1e-04,rtol = 1e-04)

def check_dyn(rho_t):   #Check all physical properties of a given evolution

    if isinstance(rho_t,list):
    
        check_all = [check_DM(rho) for rho in rho_t]

        if np.all(check_all)==True:
            return True
        else:
            print("Dynamics not physical for time index =", check_all.index(False))
            return False

    elif isinstance(rho_t,Qobj):

        check_all = check_DM(rho_t)

        if check_all==True:
            return True
        else:
            print("Dynamics not physical")
    else:
        raise Exception("AR: Input is neither a list or a Qobj")

def check_DM(rho):  #Check all physical properties of a given density matrix (DM)

    N = rho.shape[0]

    minus_prec = -10e-4
    if math.isclose(rho.tr(),1,rel_tol=1e-5)==True:
        if all(np.diag(rho)[i] >= minus_prec for i in range(N)):
            if rho.isherm==True:
                #print("Rho is a DM")
                return True
            else:
                print("Rho is NOT a proper DM: not hermitian")
        else:
            print("Rho is NOT a proper DM: Negative populations")
            p("Populations=", np.diag(rho))
    else:
        print("Rho is NOT a proper DM: Trace not one ")
        print("Trace =", rho.tr())

    return False


# In[123]:


def create_pure_basis(N):  #Needed for pure state reconstruction

    psi_basis_QN = [basis(N,i) for i in range(N)]

    return psi_basis_QN

def create_liou_basis(N): #Needed for choi reconstruction

    psi_basis = create_pure_basis(N)
    
    L_basis = [Qobj(psi_basis[i]*psi_basis[j].dag()) for i in range(N) for j in range(N)]

    return L_basis

def Random_unitary(n):  # A random unitary matrix distributed with Haar measure 
    z = (np.random.randn(n,n) + 1j*np.random.randn(n,n))/np.sqrt(2.0) 
    q,r = np.linalg.qr(z) 
    d = np.diagonal(r) 
    ph = d/np.absolute(d) 
    q = np.multiply(q,ph,q) 
    return q

def make_rdm_list(number,dim):   # create multiple random unitarys in one function
    U_rdm_list =[]
    for i in range(number):
        np.random.seed(i)
        U_rdm_list.append(Qobj(Random_unitary(dim)))
    return U_rdm_list


def find_nearest_idx(array, value):  # auxillary routine for unitary approximation(s) in the reconstruction routines
    array = np.asarray(array)
    idx = (np.abs(array - value))
    return idx.argmin()


# ## 0.2 States and operators

# In[124]:


'''Qubit states'''

# sz
psi_basis_Q = create_pure_basis(2)

gs=psi_basis_Q[0]   #Ground state |0>
es=psi_basis_Q[1]   #Exited state |1>

rho_0 = ket2dm(gs)
rho_1 = ket2dm(es)

rho_basis_Q = [rho_0,rho_1]

liou_basis_Q = create_liou_basis(2)

#sx
psi_p= 1/np.sqrt(2)*(gs + es)
psi_m= 1/np.sqrt(2)*(gs - es)

psi_basis_Q_sx = [psi_p,psi_m]

rho_p = ket2dm(psi_p)
rho_m = ket2dm(psi_m)

rho_basis_Q_sx = [rho_p,rho_m]

''' Qubit-Qubit states '''

psi_basis = create_pure_basis(4)

psi_00 = psi_basis[0]
psi_01 = psi_basis[1]
psi_10 = psi_basis[2]
psi_11 = psi_basis[3]

rho_basis = [ket2dm(psi) for psi in psi_basis]

rho_00=ket2dm(psi_basis[0])
rho_01=ket2dm(psi_basis[1])
rho_10=ket2dm(psi_basis[2])
rho_11=ket2dm(psi_basis[3])

liou_basis = create_liou_basis(4)

'''Bell states'''
#|B00> = 1 / sqrt(2)*[|0>|0>+|1>|1>] |B01> = 1 / sqrt(2)*[|0>|0>-|1>|1>] |B10> = 1 / sqrt(2)*[|0>|1>+|1>|0>] |B11> = 1 / sqrt(2)*[|0>|1>-|1>|0>]
b1 = bell_state(state='00')
b2 = bell_state(state='01')
b3 = bell_state(state='10')
b4 = bell_state(state='11')

bell_basis_psi = [b1,b2,b3,b4]

bell_basis_DM = [Qobj(ket2dm(psi),dims=rho_00.dims) for psi in bell_basis_psi]


''' Operator '''   
sp=sigmam()
sm=sigmap()
sz=sigmaz()
sx=sigmax()
sy=sigmay()


# ## 0.3 Reconstruction related

# ### 0.3.1. Prepare input states

# In[125]:


''' Mixed  '''

#AR: Eq. (1) in Paper

def create_rho_b_mix(N):
    rho_b = np.zeros([N,N])
    for i in range(1,N+1):
        for j in range(1,N+1): #because of physical indices 1,2 and numerical 0,1
            rho_b[i-1,j-1]= ((2*(N-i+1))/(N*(N+1)))* Krondelta(i,j)
            
    return Qobj(rho_b)

rho_b_mix_Q= create_rho_b_mix(2)
rho_b_mix= create_rho_b_mix(4)

#--------------------------------------------------------------------------------------------------------

''' Pure  '''

#AR: Eq. (6) in Paper

def create_rho_b_pure(N):

    rho_b_list = []

    psi_basis = create_pure_basis(N)
    
    for i in range(1,N+1):
        rho_b = ket2dm(psi_basis[i-1])    
        rho_b_list.append(rho_b)

    return rho_b_list

rho_b_pure_Q= create_rho_b_pure(2)
rho_b_pure= create_rho_b_pure(4)

#--------------------------------------------------------------------------------------------------------

#AR: Eq. (2) in Paper

def create_rho_p(N):
    rho_p = np.zeros([N,N])
    
    for i in range(N):
        for j in range(N):
            rho_p[i,j]= 1/N
            
    return Qobj(rho_p)

rho_p_Q= create_rho_p(2)
rho_p= create_rho_p(4)

#--------------------------------------------------------------------------------------------------------


def get_spectrum(rho,modus):    #just to find the spectrum in a compact manner
    N = rho.shape[0]
    
    lambda_list, psi_list = np.linalg.eig(rho)

    psi_list_qt = [Qobj(psi_list[:,i]) for i in range(N)]
    if modus=="full":
        return lambda_list, psi_list_qt
    elif modus=="red":     
    
        lambda_max = np.max(lambda_list) 
        
        idx_max = find_nearest_idx(lambda_list, lambda_max)
        
        psi_max = psi_list_qt[idx_max]

        return lambda_max, psi_max, idx_max
    else:
        raise Exception("AR: modus has to be either \"full\" or \"red\"")


# ### 0.3.2. Define fidelity

# In[126]:


def HS_Product(A,B):
    return (A.dag()*B).tr()

def gate_fidelity(A,B):
    N = Qobj(A).shape[0]

    A = Qobj(A)
    B = Qobj(B)
    
    #p("A unitary=",check_unitary(Qobj(A)))
    #p("B unitary=",check_unitary(Qobj(B)))

    Fid = 1/N*np.abs(HS_Product(A,B))

    if A==0*qeye(N) or B==0*qeye(N):
        Fid = np.nan
    return Fid


# ### 0.3.3. Define mixed reconstruction

# In[127]:


def Reconstruct_Gate_mixed(rho_b,rho_p,rho_b_T,rho_p_T): # Everything according to the paper Eq. (3)-(5) and Sec. III A

    N=rho_b_T.shape[0]

    lambda_b, psi_b = get_spectrum(rho_b,"full")

    lambda_b_T, psi_b_T = get_spectrum(rho_b_T,"full")

    def EV_pos_of_EWk(k): 
        pos = find_nearest_idx(lambda_b[k],lambda_b_T)
        return pos

    ordered= [EV_pos_of_EWk(i) for i in range(N)]
    import collections
    counts = collections.Counter(ordered) 
    dups = {key for (key, count) in counts.items() if count > 1} 
    
    overlap = [(rho_p_T*psi_b_T[ordered[k]]).overlap(psi_b_T[ordered[0]]) for k in range(1,N)]

    phi_k = [np.angle(N*overlap[k]) for k in range(N-1)]
    
    phi_k = np.insert(phi_k,0,0) # add fixed phase of 0 for phi_1
  
    U_list = [psi_b_T[EV_pos_of_EWk(k)]*psi_b[k].dag()*np.exp(1j*phi_k[k]) for k in range(N)]
    U_rc = sum(U_list)

    if len(list(dups))>=1: #degenerate image of dyn. map --> result cannot be used --> artifically set U_rc to 0*qeye(N)
        U_rc = 0*qeye(N)
        
    return U_rc


# ### 0.3.4. Define pure reconstruction

# In[128]:


def gram_schmidt(vectors):
    basis = []
    for v in vectors:
        generator = (np.vdot(b,v)*b  for b in basis)
        w = v - sum(generator)
        if (w > 1e-10).any():  
            basis.append(w/np.linalg.norm(w))
    return np.array(basis)

#numerical instablity of gram schmidt can lead to a slight non-unitarity of the resulting reconstructed matrix, see:
#https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process#Numerical_stability    
#https://gist.github.com/iizukak/1287876/edad3c337844fac34f7e56ec09f9cb27d4907cc7


# In[129]:


def Reconstruct_Gate_pure(rho_b_list,rho_p,rho_b_T_list,rho_p_T): # Everything according to the paper Eq. (6)-(7) and Sec. III B
    
    prec = 5
    N=rho_b_T_list[0].shape[0]

    spec_rho_b = [get_spectrum(rho,"red") for rho in rho_b_list] 

    psi_list_b = [spec_rho_b[i][1] for i in range(N)]
    

    spec_rho_b_T = [get_spectrum(rho,"red") for rho in rho_b_T_list]
    
    psi_list_T = [spec_rho_b_T[i][1] for i in range(N)]
 
    ev_problem_dec = False                                #if two output eigenstates coincide then the image is degenerate --> Methods cannot be used 
    for i,psi_1 in enumerate(psi_list_T):
        for j,psi_2 in enumerate(psi_list_T):
            if i!=j and psi_1==psi_2:          
                ev_problem_dec = True   
                
    psi_list_gs = []                                      #gram schmidt to obtain a complete orthnormal basis for the unit. approx. (or the purified) images
    for v in psi_list_T:
        psi_list_gs.append(np.transpose(np.array(v))[0])

    psi_list_T_new = gram_schmidt(psi_list_gs)
    
    psi_list_T_new_qt = [Qobj(psi) for psi in psi_list_T_new]     #convert to Qobj again

    phi_list = []

    try:
        
        overlap = [(rho_p_T*psi_list_T_new_qt[k]).overlap(psi_list_T_new_qt[0]) for k in range(1,N)]    
        #starts from 1 because of global gauge freedom to set phase of first entry to 0  (1/2)
  
        phi_k = [np.angle(N*overlap[k]) for k in range(N-1)]
        
        phi_list.append(phi_k)
    
        phi_list = np.insert(phi_k,0,0) # add fixed phase of 0 for phi_1 (2/2)
         
        U_list = [psi_list_T_new_qt[k]*
                  (psi_list_b[k].dag())
                  *np.exp(1j*phi_list[k]) for k in range(N)]
        
        U_rc = sum(U_list)

    except:
        #This case reflects a degenerate image, so we set the entire reconstructed artifically to zero since the methods breakdown.
        
        U_rc = 0*qeye(N)

    return U_rc


# ### 0.3.5. Define choi reconstruction

# In[130]:


def choi_to_kraus_func(q_oper):  # This is taken 1:1 from qutip: https://qutip.org/docs/4.0.2/modules/qutip/superop_reps.html
    """
    Takes a Choi matrix and returns a list of Kraus operators.
    TODO: Create a new class structure for quantum channels, perhaps as a
    strict sub-class of Qobj.
    """
    from scipy import linalg
    vals, vecs = linalg.eig(q_oper.data.todense())
    vecs = [np.array(_) for _ in zip(*vecs)]
    #print(len(vecs))
    return [Qobj(inpt=np.sqrt(val)*vec2mat(vec)) for val, vec in zip(vals, vecs)]


# In[131]:


def Choi_Routine(H,liou_basis,Lind_ops,tlist):
    N  = H.shape[0]

    if isinstance(H,list)==False:     #From a coding perspective this is unnessecary but its nice to keep the physical overview :)
        time_evo_dec = "time-independent"
    elif H.isoper:
        time_evo_dec = "time-dependent"
        p("hi")
    else:
        raise Exception("AR:H has to be either a qutip obj (time-indep.) or a list with the qutip convention (time - dep)")


    if time_evo_dec =="time-independent":
            
        Liou_op = liouvillian(H,Lind_ops) #assemble super_op directly, use Liouvillian method for mesolve
        liou_basis_T = Dyn_func(Liou_op,liou_basis,tlist,"last")    #this is kinda like rho_T but not all member are proper DM so its better to not name that way

    else:

        liou_basis_T = Dyn_func([H,Lind_ops],liou_basis,tlist,"last")  # [H,Lind_ops] because of the way dyn_func is structured in the time-dep. case

        #do NOT assemble super_op, use Lindblad ME structure method with time-dep. coherent part for mesolve
        
    Choi_matrix = sum([tensor(liou_basis[i],(liou_basis_T[i])) for i in 
                  range(len(liou_basis))])

    if not math.isclose(sum(np.real(np.linalg.eig(Choi_matrix)[0])),N,rel_tol=1e-5):   
        #[0] takes the output of np.eig which are the eigenvalues, [1] would be the eigenstates
        raise Exception("AR:Sum of the eigenvalues of choi matrix is not equal to N")
    
    krauss_ops = choi_to_kraus_func(Choi_matrix)

    krauss_sum_list = [(krauss_ops[i].dag())*krauss_ops[i] for i in range(len(krauss_ops))]

    diff = np.abs((sum(krauss_sum_list)-qeye(N)).full())
    if not np.max(diff)<1e-6:
        raise Exception("AR:Sum of the krauss op. not equal to identity")
                        
    spec = get_spectrum(Choi_matrix,"full")

    ew, ev = spec
    
    max_idx = find_nearest_idx(ew,np.max(ew))  #needed for unitary approximation, its picking the "correct" channel of all the channels in the choi matrix
    
    krauss_sel = krauss_ops[max_idx]
    
    V, D, W = np.linalg.svd(krauss_sel, full_matrices=True)  #needed to obtain a clean unitary matrix, remove stretching part and keep rotations
    
    U_rc = Qobj(V)*Qobj(W)

    return U_rc, liou_basis_T, Choi_matrix


# ### 0.3.6. Test reconstruction

# In[132]:


def find_global_phase_func(U_rc,U_true):
    
    def L2_norm(A):
        return np.abs(np.linalg.eigvalsh(A)).max()   
        #https://stackoverflow.com/questions/33600328/computing-the-spectral-norms-of-1m-hermitian-matrices-numpy-linalg-norm-is-t

    ''' Remark '''  #delete after reading
    # If one would to try something like,
    def Fid_norm(A,B):
        return 1-np.real(gate_fidelity(A,B))  #Eq. (16), 
        
    # that this does not make sense because fidelity is global phase agnostic, so optimizing with regard to Fid is pointless.
           
    fun = lambda x: L2_norm(np.array(U_rc)*phase_func(x)-np.array(U_true))  # define minimization function

    if U_true[1,0]!=0 and U_rc[1,0]!=0:              #take the [1,0] entry as an initial point for comparison to get the global phase
        guess = np.real(U_true[1,0]/U_rc[1,0])  
    elif U_true[1,1]!=0 and U_rc[1,1]!=0:            #second try if [1,0] are both zero
        guess = np.real(U_true[1,1]/U_rc[1,1])
    else:
        guess = 1                               # if both entries are zero
    res = minimize(fun, guess)                  # solution is "optimal" global phase with regard to either L2 or Fid norm 
    
    return res.x[0]


# In[133]:


def Test_construction(U_rc, U_true):
    N = U_true.shape[0]

    print_dec= False  #whether we want print statements or not, useful for examples, bad for calculations

    compare_fids = True   #whether you want to compare the fids of U_rc and U_true
    fid_cutoff = 0.5
    
    if U_rc == U_true:
        if print_dec==True:
            print("Construction successful without global phase")
        global_phase_sol = None
        
    else:
        if U_rc != U_true:
            
            global_phase_sol = find_global_phase_func(U_rc,U_true) 

            U_rc_global = U_rc*phase_func(global_phase_sol)


            if compare_fids==True:

                gate_fid = gate_fidelity(U_rc,U_true)

                if gate_fid >= fid_cutoff:
                    test_res = True
                else:
                    test_res = False
            
            if print_dec==True:
                if test_res == True:
                    print("Construction successful with global phase")
                if test_res == False:
                    print("Construction NOT successful with global phase")
                    print("Gate_fid=",gate_fid)

            if compare_fids == False:
                if U_rc==0*qeye(N):
                    
                    global_phase_sol = np.nan

            else:
                if U_rc==0*qeye(N) or test_res==False:
                    
                    global_phase_sol = np.nan
            
                
    return global_phase_sol


# ### 0.3.7 Reconstruction routine

# In[134]:


def Reconstruction_routine(U_true_list, L_ops, method, tlist):

    N  = U_true_list[0].shape[0]

    U_rc_list = []
    global_phases_list = []

    for i,U_true in enumerate(U_true_list):

        H_true = find_H(U_true)

        Liou_op = liouvillian(H_true, L_ops)

        rho_p = create_rho_p(N)
            
        rho_p_T = Dyn_func(Liou_op, rho_p, tlist,"last")
        check_dyn(rho_p_T)
        
        if method == "pure":

            rho_b_pure = create_rho_b_pure(N)

            rho_b_pure_T = [Dyn_func(Liou_op, rho_b_idx, tlist,"last") for rho_b_idx in rho_b_pure]
            check_dyn(rho_b_pure_T)

            U_rc = Reconstruct_Gate_pure(rho_b_pure,rho_p, rho_b_pure_T, rho_p_T)

        elif method=="mixed":

            rho_b_mix = create_rho_b_mix(N)

            rho_b_mix_T = Dyn_func(Liou_op, rho_b_mix, tlist,"last")
            check_dyn(rho_b_mix_T)

            U_rc = Reconstruct_Gate_mixed(rho_b_mix,rho_p, rho_b_mix_T, rho_p_T)

        elif method=="choi":

            liou_basis = create_liou_basis(N)

            U_rc, liou_T, Choi_mat = Choi_Routine(H_true, liou_basis, L_ops, tlist) 
            
        global_phase = Test_construction(U_rc,U_true)
        
        if global_phase==np.nan:
            print("Construction NOT successful for U=", U_true_list[i])

        if check_unitary(U_rc)==False and np.isnan(global_phase)==False:  
            #second one is needed because we set artifically set global phase to np.nan if the imag. is deg., see func "Test_construction"
            raise Exception("AR: U_rc not unitary")

        U_rc_list.append(U_rc)
        global_phases_list.append(global_phase)
            
            
    return U_rc_list, global_phases_list


# ## 0.4 Describe and calculate quantum dynamics

# In[135]:


''' Unitäre Propgation'''
def unitary_rho_T(U,rho0):
    rho_T = U*rho0*U.dag()
    return rho_T

def L_op(T,op):
    return 1/T*op

def U_t(H,t):
    U_exp = -1j* H* t
    return U_exp.expm()

''' Dissipation '''

def liouvillian(H_S, Lind_ops):

    Liouv = superoperator.liouvillian(H_S, c_ops=Lind_ops)
    
    return Liouv

def mesolve_list_to_rho_t(Full_Dyn, time_idx):
    
    if isinstance(Full_Dyn,list): #list of times and list of different time evolutions

        
        if time_idx=="all":
            return [[Full_Dyn[j].states[i] for i in range(len(Full_Dyn[0].states))] for j in range(len(Full_Dyn))]
        elif time_idx=="last":
            return [Full_Dyn[j].states[-1] for j in range(len(Full_Dyn))]
        else:
            raise Exception("AR:Variable time_idx has to be set zo either all or last") 
    
    else:

        if time_idx=="all":
            return [Full_Dyn.states[i] for i in range(len(Full_Dyn.states))]
        elif time_idx=="last":
            return Full_Dyn.states[-1]
        else:
            raise Exception("AR:Variable time_idx has to be set zo either all or last") 
        

options = Options()
options.nsteps = 2000
options.atol = 1e-10
options.rtol = 1e-10

def Dyn_func(Prop_op, inits,tlist,time_idx):

    if Prop_op.issuper: # Time -independent dynamics

        Liou = Prop_op

        if isinstance(inits,list):
            rho_init_list = inits 
            Full_Dyn = [mesolve(Liou,rho,tlist,[],options=options) for rho in rho_init_list]
        else:
            rho_init = inits
            Full_Dyn = mesolve(Liou,rho_init,tlist,[],options=options)

    elif isinstance(Prop_op,list): # Time -dependent dynamics
        
        H_t = Prop_op[0]
        Lind_ops = Prop_op[1]
        
        Full_Dyn = [mesolve(H_t,rho,tlist,Lind_ops,options=options) for rho in rho_init_list]

    return mesolve_list_to_rho_t(Full_Dyn,time_idx)


# # 1. Reconstruction of a unitary evolution

# ## 1.0 Dynamics

# In[151]:


L_test = liouvillian(sz, sp)   # liouvillian(coherent part, dissipative part)

rho_T_test = Dyn_func(L_test, rho_0, tlist,"last")

rho_t_test = Dyn_func(L_test, rho_0, tlist,"all")

p("rho after propagation at t=T")
p(rho_T_test)
p("----------------")
p("rho as a function of (discretized) t")
p(rho_t_test)


# ## 1.1 Mixed state reconstruction and meaning of global phase

# In[137]:


U_true = sy

U_test = Reconstruct_Gate_mixed(rho_b_mix_Q,rho_p_Q, unitary_rho_T(U_true,rho_b_mix_Q),unitary_rho_T(U_true,rho_p_Q))

p("U_rc without global phase",U_test)
p("F_gate",gate_fidelity(U_true,U_test))


# In[138]:


Global_phase = Test_construction(U_test,U_true)

p("Calculated global phase",np.round(Global_phase,2))

p("U_rc with global phase",Qobj(np.round(U_test*phase_func(Global_phase),2)))


# In[139]:


Global_phase = Test_construction(sx,U_true)


# ## 1.2 Pure state reconstruction

# In[140]:


U_true = sy

rho_b_pure_Q_T = [unitary_rho_T(U_true,rho_b_idx) for rho_b_idx in rho_b_pure_Q]

U_test = Reconstruct_Gate_pure(rho_b_pure_Q,rho_p_Q, rho_b_pure_Q_T, unitary_rho_T(U_true,rho_p_Q))

p("U_rc without global phase",U_test)
p("F_gate",gate_fidelity(U_true,U_test))


# ## 1.3 Choi reconstruction

# i) It is rather "overkill" to use the Choi reconstruction if the dynamics is unitary but we do it here for the sake of the example...
# 
# ii) tlist last time = 1  <--> Channel description since then U = exp (- i H T) = exp (- i H)

# In[141]:


U_true = sx

H_true = find_H(U_true)

U_test, rho_T_test, Choi_test = Choi_Routine(H_true, liou_basis_Q, [], tlist)   

p("U_test:",r(U_test))
p("Choi_mat", r(Choi_test))


# # 2. Reconstruction of a non-unitary evolution

# ## 2.1 Pure state reconstruction: Weak Amplitude damping (T1)

# ### 2.1.1 Specify U directly

# In[142]:


U_true = sx

H = find_H(U_true)

L_T1 = liouvillian(H, 0.05*sm)

L_test = L_T1

rho_b_pure_Q_T = [Dyn_func(L_test, rho_b_idx, tlist,"last") for rho_b_idx in rho_b_pure_Q]

rho_p_Q_T = Dyn_func(L_test, rho_p_Q, tlist,"last")

U_test = Reconstruct_Gate_pure(rho_b_pure_Q,rho_p_Q, rho_b_pure_Q_T, rho_p_Q_T)

p("U_rc without global phase",U_test)

p("Rounded U_rc without global phase",r(U_test))

p("Is U unitary?",check_unitary(U_test))

p("F_gate",gate_fidelity(U_true,U_test))


# ### 2.1.2 Specify H directly

# In[143]:


H = sx

L_T1 = liouvillian(H, 0.05*sm)

U_true = U_t(H,tlist[-1])

L_test = L_T1

rho_b_pure_Q_T = [Dyn_func(L_test, rho_b_idx, tlist,"last") for rho_b_idx in rho_b_pure_Q]

rho_p_Q_T = Dyn_func(L_test, rho_p_Q, tlist,"last")

U_test = Reconstruct_Gate_pure(rho_b_pure_Q,rho_p_Q, rho_b_pure_Q_T, rho_p_Q_T)

p("U_rc without global phase",U_test)

p("F_gate",gate_fidelity(U_true,U_test))


# ## 2.2 Pure state reconstruction: Strong Amplitude damping (T1)

# In[144]:


U_true = sx

H = find_H(U_true)

L_T1 = liouvillian(H, 10*sm)

L_test = L_T1

rho_b_pure_Q_T = [Dyn_func(L_test, rho_b_idx, tlist,"last") for rho_b_idx in rho_b_pure_Q]

rho_p_Q_T = Dyn_func(L_test, rho_p_Q, tlist,"last")

U_test = Reconstruct_Gate_pure(rho_b_pure_Q,rho_p_Q, rho_b_pure_Q_T, rho_p_Q_T)

p("U_rc without global phase",U_test)

p("F_gate",gate_fidelity(U_true,U_test))


# i.) Method dont make sense anymore, non-unitarity of the map is to strong ---> image are degenerate
# 
# ii.) This example just illustrates how the output U_rc is set to 0*qeye(N) if the methods break down.
# 
# iii.) In this regime, the entire propagation with a Lindblad ME (or any other standard ME) would be pointless so thats not a real limitation...

# ## 2.3 Pure state reconstruction: Weak pure dephasing (T2)

# In[145]:


U_true = sx

H = find_H(U_true)

L_T1 = liouvillian(H, 0.05*sz)

L_test = L_T1

rho_b_pure_Q_T = [Dyn_func(L_test, rho_b_idx, tlist,"last") for rho_b_idx in rho_b_pure_Q]

rho_p_Q_T = Dyn_func(L_test, rho_p_Q, tlist,"last")

U_test = Reconstruct_Gate_pure(rho_b_pure_Q,rho_p_Q, rho_b_pure_Q_T, rho_p_Q_T)

p("U_rc without global phase",U_test)

p("Rounded U_rc without global phase",r(U_test))

p("Is U unitary?",check_unitary(U_test))

p("F_gate",gate_fidelity(U_true,U_test))


# ## 2.4 Choi reconstruction: Weak pure dephasing (T2)

# In[146]:


U_true = sx

H_true = find_H(U_true)

L_T1 = 0.05*sz

U_test, rho_T_test, Choi_test = Choi_Routine(H_true, liou_basis_Q, L_T1, tlist)   

p("U_test:",r(U_test))
p("Choi_mat", r(Choi_test))


# # 3. Application: Random single qubit gates

# In[147]:


U_rdm_list = make_rdm_list(10,2)

L_ops = 0.05*sm

U_rc_list_pure , global_phases_list_pure = Reconstruction_routine(U_rdm_list, L_ops , "pure",tlist)

U_rc_list_mixed , global_phases_list_mixed = Reconstruction_routine(U_rdm_list, L_ops , "mixed",tlist)

U_rc_list_choi , global_phases_list_choi = Reconstruction_routine(U_rdm_list, L_ops , "choi",tlist)


# In[148]:


gate_fids_pure = [gate_fidelity(U_rdm_list[i],U_rc_list_pure[i]) for i in range(len(U_rdm_list))]


# In[149]:


p(gate_fids_pure)


# For the paper we defined functions that average over each of the seeds... but that is not important... 
