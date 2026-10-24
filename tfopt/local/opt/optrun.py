"""JAXopt local solvers with explicit feasibility and convergence reporting."""
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter
import warnings
import numpy as np
import jax
import jax.numpy as jnp
import jaxopt
from tfopt.local.objfn.minfn import objective_wrapper
from tfopt.local.optcon.feasibility import ParameterGeometry


def _get_constraint_violation(res):
    return float(getattr(res, 'constr_violation', np.inf))


def _result_sort_key(res):
    feasible = bool(getattr(res, 'feasible', _get_constraint_violation(res) <= 1e-8))
    return (not feasible, not bool(getattr(res,'success',False)), _get_constraint_violation(res),
            float(res.fun) if np.isfinite(res.fun) else np.inf, float(getattr(res,'runtime_s',np.inf)))


def _clip_to_bounds(x,bounds):
    lo,hi=np.asarray(bounds).T
    return np.clip(x,lo,hi)


def generate_multistart_x0(x0,bounds,n_starts,seed=0,jitter_frac=.05,p_random=.3,*,geometry=None):
    if n_starts < 1:
        raise ValueError('n_starts must be positive')
    rng=np.random.default_rng(seed)
    lo,hi=np.asarray(bounds).T
    starts=[_clip_to_bounds(np.asarray(x0,dtype=float).copy(),bounds)]
    for _ in range(1,n_starts):
        value=rng.uniform(lo,hi) if rng.random()<p_random else x0+rng.normal(0,jitter_frac,len(x0))*(hi-lo)
        starts.append(_clip_to_bounds(value,bounds))
    if geometry is not None:
        starts=[np.asarray(geometry.project(jnp.asarray(value))) for value in starts]
    return starts


@dataclass(frozen=True)
class MultiStartConfig:
    n_starts: int = 4
    n_jobs: int = 1
    seed: int = 0
    jitter_frac: float = .05
    p_random: float = .3
    backend: str = 'sequential'
    prefer: str = 'threads'
    method: str = 'lbfgsb'
    maxiter: int = 1000
    tol: float = 1e-7
    feasibility_tol: float = 1e-8
    allow_nonsmooth: bool = False


class _Engine:
    def __init__(self,bounds,lin_cons,args,method,maxiter,tol,feasibility_tol,allow_nonsmooth):
        expression,regs,protein,sites,n_reg,T,n_genes,starts,counts,loss=args
        if loss not in range(7):
            raise ValueError('loss_type must be 0..6')
        aliases={'l-bfgs-b':'lbfgsb','projectedgradient':'projected-gradient','lbfgs':'unconstrained'}
        self.method=aliases.get(method.lower(),method.lower())
        if self.method not in ('lbfgsb','projected-gradient','non-negative','unconstrained'):
            raise ValueError(f'Unsupported method {method!r}; use lbfgsb, projected-gradient, non-negative or unconstrained. SLSQP/trust-constr have no silent substitution.')
        if loss in (1,5) and self.method in ('lbfgsb','unconstrained'):
            if not allow_nonsmooth:
                raise ValueError('MAE/L1 is nonsmooth: use projected-gradient or explicitly set allow_nonsmooth=true for quasi-Newton limitations')
            warnings.warn('Quasi-Newton method on nonsmooth MAE/L1; convergence is not guaranteed',RuntimeWarning)
        bounds=np.asarray(bounds,dtype=float).copy()
        if self.method=='non-negative':
            bounds[:,0]=np.maximum(bounds[:,0],0)
        self.geometry=ParameterGeometry(bounds,regs,starts,counts,n_genes,n_reg,lin_cons)
        self.tol,self.feasibility_tol=tol,feasibility_tol
        self.fun=lambda x: objective_wrapper(x,*args)
        if self.method=='lbfgsb':
            self.solver=jaxopt.LBFGSB(fun=lambda z:self.fun(self.geometry.decode(z)),maxiter=maxiter,tol=tol)
        elif self.method in ('projected-gradient','non-negative'):
            self.solver=jaxopt.ProjectedGradient(fun=self.fun,projection=self.geometry.project,maxiter=maxiter,tol=tol,acceleration=False)
        else:
            self.solver=jaxopt.LBFGS(fun=self.fun,maxiter=maxiter,tol=tol)

    def run(self,x0):
        begin=perf_counter();geom=self.geometry
        if self.method=='lbfgsb' and geom.dimension==0:
            x=geom.decode(jnp.empty(0));error=0.;nit=0;failed=False
        else:
            if self.method=='lbfgsb':
                initial=jnp.asarray(geom.encode(x0))
                step=self.solver.run(initial,bounds=(jnp.zeros_like(initial),jnp.ones_like(initial)))
                x=geom.decode(step.params)
            elif self.method in ('projected-gradient','non-negative'):
                step=self.solver.run(geom.project(jnp.asarray(x0)))
                x=step.params
            else:
                step=self.solver.run(jnp.asarray(x0,dtype=jnp.float64));x=step.params
            error=float(step.state.error);nit=int(step.state.iter_num)
            failed=bool(getattr(step.state,'failed_linesearch',False))
        x=np.asarray(x);fun=float(self.fun(x));violation=geom.violation(x)
        feasible=violation<=self.feasibility_tol
        converged=np.isfinite(error) and error<=self.tol and not failed
        success=bool(np.isfinite(fun) and converged and feasible)
        return SimpleNamespace(x=x,fun=fun,success=success,status=0 if success else 1,
            message='Converged and feasible' if success else f'converged={converged}, feasible={feasible}, failed_linesearch={failed}',
            nit=nit,constr_violation=violation,final_error=error,feasible=feasible,
            runtime_s=perf_counter()-begin,method=self.method,penalized_fun=fun,constraint_penalty=0.)


def run_optimizer(x0,bounds,lin_cons,expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,
                  n_genes,beta_start_indices,num_psites,loss_type,*,method='lbfgsb',maxiter=1000,tol=1e-7,
                  feasibility_tol=1e-8,allow_nonsmooth=False,_engine=None):
    args=(expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type)
    engine=_engine or _Engine(bounds,lin_cons,args,method,maxiter,tol,feasibility_tol,allow_nonsmooth)
    return engine.run(x0)


def run_optimizer_multistart(x0,bounds,lin_cons,expression_matrix,regulators,tf_protein_matrix,psite_tensor,
                            n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type,run_optimizer_func=run_optimizer,
                            cfg=None,polish=True):
    cfg=cfg or MultiStartConfig()
    args=(expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type)
    engine=_Engine(bounds,lin_cons,args,cfg.method,cfg.maxiter,cfg.tol,cfg.feasibility_tol,cfg.allow_nonsmooth)
    starts=generate_multistart_x0(x0,bounds,cfg.n_starts,cfg.seed,cfg.jitter_frac,cfg.p_random,geometry=engine.geometry)
    # Reuse one solver/JIT closure and avoid CPU-process JAX oversubscription.
    def solve(value):
        if run_optimizer_func is run_optimizer:
            return run_optimizer_func(value,bounds,lin_cons,*args,_engine=engine)
        return run_optimizer_func(value,bounds,lin_cons,*args)
    results=[]
    for i,value in enumerate(starts):
        result=solve(value);result.start_id=i;result.start_x0=value;result.seed=cfg.seed+i
        results.append(result)
    results.sort(key=_result_sort_key)
    best=results[0]
    if polish:
        candidate=solve(best.x)
        candidate.start_id=best.start_id;candidate.seed=best.seed;candidate.start_x0=best.x
        best=min((best,candidate),key=_result_sort_key)
    return best,results
