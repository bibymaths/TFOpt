"""Bounded affine alpha/beta geometry, permitting signed beta coefficients."""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

class ParameterGeometry:
    def __init__(self, bounds, regulators, beta_starts, counts, n_genes, n_reg, constraints=()):
        self.lower, self.upper = np.asarray(bounds, dtype=float).T.copy()
        if np.any(~np.isfinite(self.lower)) or np.any(~np.isfinite(self.upper)) or np.any(self.lower > self.upper):
            raise ValueError('Finite ordered parameter bounds are required')
        self.groups = []
        n_alpha = n_genes*n_reg
        regs = np.asarray(regulators)
        if regs.shape != (n_genes,n_reg):
            raise ValueError('Regulator matrix shape does not match parameter layout')
        for i in range(n_genes):
            indices = np.arange(i*n_reg,(i+1)*n_reg)
            valid = regs[i] >= 0
            if not valid.any():
                raise ValueError('Gene has no valid regulators')
            if np.any(self.lower[indices[~valid]] > 0) or np.any(self.upper[indices[~valid]] < 0):
                raise ValueError('Padded alpha bounds must permit zero')
            self.lower[indices[~valid]] = self.upper[indices[~valid]] = 0.
            self.lower[indices[valid]] = np.maximum(self.lower[indices[valid]],0.)
            self.upper[indices[valid]] = np.minimum(self.upper[indices[valid]],1.)
            self.groups.append((indices[valid],1.))
        for start,count in zip(beta_starts,counts):
            indices = np.arange(n_alpha+int(start),n_alpha+int(start)+1+int(count))
            self.groups.append((indices,1.))
        for con in constraints:
            if len(con.indices) == 1 and con.target == 0:
                idx=con.indices[0]
                if self.lower[idx] > 0 or self.upper[idx] < 0:
                    raise ValueError('Fixed-zero beta is outside configured bounds')
                self.lower[idx]=self.upper[idx]=0.
        self.free_groups=[]
        self.fixed=np.zeros(len(bounds))
        for indices,target in self.groups:
            lo,hi=self.lower[indices],self.upper[indices]
            if np.any(lo>hi) or lo.sum()>target+1e-12 or hi.sum()<target-1e-12:
                raise ValueError('Infeasible group sum under configured bounds')
            fixed=indices[lo==hi]
            self.fixed[fixed]=self.lower[fixed]
            free=indices[lo<hi]
            remaining=target-self.lower[fixed].sum()
            if len(free):
                self.free_groups.append((free,float(remaining)))
        self.dimension=sum(max(len(idx)-1,0) for idx,_ in self.free_groups)

    def decode(self, z):
        """Sequential bounded stick allocation: a box maps exactly into group sums."""
        x=jnp.asarray(self.fixed)
        offset=0
        for indices,target in self.free_groups:
            remaining=jnp.asarray(target)
            for pos,idx in enumerate(indices):
                tail=indices[pos+1:]
                low=jnp.maximum(self.lower[idx],remaining-self.upper[tail].sum())
                high=jnp.minimum(self.upper[idx],remaining-self.lower[tail].sum())
                if pos == len(indices)-1:
                    value=remaining
                else:
                    value=low+jnp.clip(z[offset],0.,1.)*jnp.maximum(high-low,0.)
                    offset+=1
                x=x.at[idx].set(value)
                remaining=remaining-value
        return x

    def encode(self,x):
        x=np.asarray(self.project(jnp.asarray(x)))
        values=[]
        for indices,target in self.free_groups:
            remaining=target
            for pos,idx in enumerate(indices[:-1]):
                tail=indices[pos+1:]
                low=max(self.lower[idx],remaining-self.upper[tail].sum())
                high=min(self.upper[idx],remaining-self.lower[tail].sum())
                values.append(np.clip((x[idx]-low)/(high-low),0,1) if high>low else .5)
                remaining-=x[idx]
        return np.asarray(values,dtype=float)

    def project(self,x,hyperparams=None):
        """Euclidean projection on disjoint bounded affine-sum groups.

        Compiled once per geometry (I1): called eagerly, the per-group loops were traced and compiled again on
        every call (745 s for 64 starting points on the shipped problem). Same operations as ``_project_impl``.
        """
        compiled=self.__dict__.get('_project_compiled')
        if compiled is None:
            compiled=self._project_compiled=jax.jit(self._project_impl)
        return compiled(jnp.asarray(x))

    def _project_impl(self,x):
        """The projection itself: per group, bisection (80 steps) for the shift that meets the sum in the box."""
        result=jnp.asarray(self.fixed)
        for indices,target in self.free_groups:
            idx=jnp.asarray(indices)
            low=jnp.asarray(self.lower[indices]); high=jnp.asarray(self.upper[indices])
            v=x[idx]
            left=jnp.min(v-high); right=jnp.max(v-low)
            def step(_,interval):
                a,b=interval;mid=(a+b)/2
                mass=jnp.sum(jnp.clip(v-mid,low,high))
                return jnp.where(mass>target,mid,a),jnp.where(mass>target,b,mid)
            a,b=lax.fori_loop(0,80,step,(left,right))
            result=result.at[idx].set(jnp.clip(v-(a+b)/2,low,high))
        return result

    def violation(self,x):
        x=np.asarray(x)
        if not np.all(np.isfinite(x)):
            return float('inf')
        errors=[0.,float(np.max(self.lower-x)),float(np.max(x-self.upper))]
        errors.extend(abs(x[idx].sum()-target) for idx,target in self.groups)
        return float(max(errors))
