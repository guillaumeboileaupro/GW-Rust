# SPDX-License-Identifier: GPL-3.0-only
"""Independent stdlib oracle for finite time-varying response and phase."""
import math
import struct
import unittest

from gw_rust_native import StationaryFourierPlan, real_gaussian_nll


def pack(values):
    return struct.pack("<"+"d"*len(values),*values)


def unpack(blob):
    return struct.unpack("<"+"d"*(len(blob)//8),blob)


class TimeVaryingFourierTests(unittest.TestCase):
    def test_exact_finite_response_and_covariance(self):
        for n,overlap,window,detrend in ((7,0,"boxcar",False),(8,3,"hann",True)):
            k,outputs,latents=2,2,2
            bins=[1,n//2]
            delays=[0,2]
            p=StationaryFourierPlan(n,overlap,k,window,detrend,bins)
            used,per,rows=p.dimensions
            length=used+max(delays)
            rho=.52
            lags=[]
            for h in range(length):
                lags.extend((rho**h,.6*rho**abs(h-1),.6*rho**(h+1),rho**h))
            response=[(.4+.2*math.cos(.23*t+j+o+a))*(1. if o==a else -.7)
                      for t in range(used) for j in range(len(delays))
                      for o in range(outputs) for a in range(latents)]
            x=[math.sin(.31*i) for i in range(length*latents)]
            def h(t,j,o,a):
                return response[((t*len(delays)+j)*outputs+o)*latents+a]
            def cov(i,j):
                t,a=divmod(i,latents);u,b=divmod(j,latents)
                if u<t:t,u,a,b=u,t,b,a
                return lags[((u-t)*latents+a)*latents+b]
            # Independent explicit dense response matrix.
            mat=[]
            for t in range(used):
                for o in range(outputs):
                    row=[0.]*(length*latents)
                    for j,delay in enumerate(delays):
                        for a in range(latents):
                            row[(t+max(delays)-delay)*latents+a]+=h(t,j,o,a)
                    mat.append(row)
            y=[sum(a*b for a,b in zip(row,x)) for row in mat]
            got=unpack(p.apply_time_varying_response(outputs,latents,delays,
                        pack(response),pack(x),8_000_000,20_000_000))
            for a,b in zip(y,got):self.assertAlmostEqual(a,b,delta=2e-14)
            w=[1. if window=="boxcar" else .5-.5*math.cos(2*math.pi*i/n) for i in range(n)]
            norm=math.sqrt(sum(v*v for v in w))
            basis=[]
            for s in range(k):
                for o in range(outputs):
                    for bin_index in bins:
                        for imag in (False,) if (n%2==0 and bin_index==n//2) else (False,True):
                            v=[w[i]*(-math.sin(2*math.pi*bin_index*i/n) if imag else
                                   math.cos(2*math.pi*bin_index*i/n))/norm for i in range(n)]
                            if detrend:
                                mean=sum(v)/n
                                v=[a-mean for a in v]
                            basis.append([sum(v[i]*mat[((n-overlap)*s+i)*outputs+o][j]
                                               for i in range(n)) for j in range(length*latents)])
            expected=[sum(a[i]*b[j]*cov(i,j) for i in range(len(a)) for j in range(len(b)))
                      for a in basis for b in basis]
            got=unpack(p.time_varying_covariance(outputs,latents,delays,pack(response),
                                                 pack(lags),8_000_000,20_000_000))
            self.assertEqual(len(got),(rows*outputs)**2)
            for a,b in zip(expected,got):self.assertAlmostEqual(a,b,delta=2e-13)

    def test_shape_order_budgets_and_rank_rejection(self):
        p=StationaryFourierPlan(2,0,2,"boxcar",False,[0,1])
        h=pack([1.,0.,0.,2.,3.,0.,1.,1.])
        r=pack([1.,0.,0.,0.,0.])
        c=p.time_varying_covariance(1,1,[0,1],h,r,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            real_gaussian_nll(pack([0.]*4),c,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            p.time_varying_covariance(1,1,[1,0],h,r,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            p.time_varying_covariance(1,1,[0,1],h,r[:-8],1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            p.apply_time_varying_response(1,1,[0,1],h,pack([1.]*4),1_000_000,1_000_000)
        with self.assertRaises(MemoryError):
            p.time_varying_covariance(1,1,[0,1],h,r,32,1_000_000)
        with self.assertRaises(ValueError):
            p.time_varying_covariance(1,1,[0,1],h,r,1_000_000,1)
        with self.assertRaises(ValueError):
            p.time_varying_covariance(1,1,[0,1],h,pack([1.,.9,-.9,0.,0.]),1_000_000,1_000_000)
