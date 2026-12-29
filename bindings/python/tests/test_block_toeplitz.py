# SPDX-License-Identifier: GPL-3.0-only
import math
import struct
import unittest

from gw_rust_native import (StationaryFourierPlan, block_toeplitz_nll,
                            block_toeplitz_log_determinant, real_gaussian_nll)


def pack(a):
    return struct.pack("<"+"d"*len(a),*a)


def unpack(a):
    return struct.unpack("<"+"d"*(len(a)//8),a)


def dense(r,n,c):
    out=[]
    for i in range(n*c):
        t,a=divmod(i,c)
        for j in range(n*c):
            u,b=divmod(j,c)
            out.append(r[((u-t)*c+a)*c+b] if u>=t else r[((t-u)*c+b)*c+a])
    return out


class BlockToeplitzTests(unittest.TestCase):
    def test_directed_physical_lags_dense_oracle(self):
        for rho in (.65,-.5):
            n,c=16,2
            s,t=1e-22,1e-16
            r=[]
            for h in range(n):
                r.extend((s*s*rho**h,s*t*.6*rho**abs(h-1),
                          s*t*.6*rho**(h+1),t*t*rho**h))
            z=[math.sin(i*.39)*(s,t)[i%2] for i in range(n*c)]
            ref=real_gaussian_nll(pack(z),pack(dense(r,n,c)),10_000_000,20_000_000)
            got=block_toeplitz_nll(pack(z),pack(r),n,c,10_000_000,20_000_000)
            self.assertAlmostEqual(got,ref,delta=2e-10)
            ld=block_toeplitz_log_determinant(pack(r),n,c,10_000_000,20_000_000)
            zero=real_gaussian_nll(pack([0.]*(n*c)),pack(dense(r,n,c)),10_000_000,20_000_000)
            self.assertAlmostEqual(ld,2*zero-n*c*math.log(2*math.pi),delta=2e-10)

    def test_compact_projected_blocks_and_likelihood(self):
        n,k,c=9,4,2
        p=StationaryFourierPlan(n,4,k,"hann",True,[1,3])
        length,q,_=p.dimensions
        lags=[1.,0.,0.,1.,0.,.6,0.,0.]+[0.]*(4*(length-2))
        budget,work=10_000_000,40_000_000
        compact=p.multichannel_covariance_blocks(c,pack(lags),budget,work)
        full=p.multichannel_covariance(c,pack(lags),budget,work)
        self.assertEqual(len(compact),8*k*(q*c)**2)
        self.assertEqual(unpack(full),tuple(dense(unpack(compact),k,q*c)))
        data=pack([math.cos(i*.29) for i in range(length*c)])
        z=p.multichannel_coefficients(c,data,budget,work)
        self.assertAlmostEqual(block_toeplitz_nll(z,compact,k,q*c,budget,work),
                               real_gaussian_nll(z,full,budget,work),delta=2e-11)

    def test_fail_closed_singular_and_budget(self):
        p=StationaryFourierPlan(4,2,2,"boxcar",False,[0,1,2])
        length,q,_=p.dimensions
        lags=[1.]+[0.]*(length-1)
        compact=p.multichannel_covariance_blocks(1,pack(lags),1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            block_toeplitz_nll(pack([0.]*(q*2)),compact,2,q,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            block_toeplitz_log_determinant(pack([1.,.9,-.9]),3,1,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            block_toeplitz_nll(pack([0.]),pack([1.,0.]),2,1,1_000_000,1_000_000)
        with self.assertRaises(MemoryError):
            block_toeplitz_log_determinant(pack([1.,0.]),2,1,16,1_000_000)
        with self.assertRaises(ValueError):
            block_toeplitz_log_determinant(pack([1.,0.]),2,1,1_000_000,1)
