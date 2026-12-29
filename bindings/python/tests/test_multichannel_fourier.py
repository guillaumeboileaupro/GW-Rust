# SPDX-License-Identifier: GPL-3.0-only
"""Independent direct finite-lag oracle (stdlib only)."""
import math
import struct
import unittest

from gw_rust_native import StationaryFourierPlan, real_gaussian_nll


def pack(values):
    return struct.pack("<"+"d"*len(values), *values)


def unpack(blob):
    return struct.unpack("<"+"d"*(len(blob)//8), blob)


class MultichannelFourierTests(unittest.TestCase):
    def test_directed_lag_oracle(self):
        for n, overlap, window, detrend in ((7, 0, "boxcar", False), (8, 3, "hann", True)):
            bins = [1, n//2]
            count, channels = 2, 2
            plan = StationaryFourierPlan(n, overlap, count, window, detrend, bins)
            length, q, rows = plan.dimensions
            # x=u, y=.6*u(t-1)+.8*v, independent white u and v.
            lags = [1.,0.,0.,1.,0.,.6,0.,0.] + [0.]*(4*(length-2))
            w = [1. if window=="boxcar" else .5-.5*math.cos(2*math.pi*i/n) for i in range(n)]
            norm = math.sqrt(sum(x*x for x in w))
            basis = []
            for s in range(count):
                for ch in range(channels):
                    for k in bins:
                        for imaginary in (False,) if (n%2==0 and k==n//2) else (False,True):
                            v = [w[i]*(-math.sin(2*math.pi*k*i/n) if imaginary else
                                       math.cos(2*math.pi*k*i/n))/norm for i in range(n)]
                            if detrend:
                                mean = sum(v)/n
                                v = [x-mean for x in v]
                            row = [0.]*(length*channels)
                            for i,x in enumerate(v):
                                row[((n-overlap)*s+i)*channels+ch] = x
                            basis.append(row)
            self.assertEqual(plan.multichannel_dimensions(2),(length*2,q*2,rows*2))
            def cov(i,j):
                t,a=divmod(i,channels)
                u,b=divmod(j,channels)
                if u<t:
                    t,u,a,b=u,t,b,a
                return lags[((u-t)*channels+a)*channels+b]
            expected = [sum(x*y*cov(i,j) for i,x in enumerate(a)
                            for j,y in enumerate(b)) for a in basis for b in basis]
            got = unpack(plan.multichannel_covariance(2,pack(lags),2_000_000,20_000_000))
            for a,b in zip(expected,got):
                self.assertAlmostEqual(a,b,delta=8e-14)
            samples = [math.cos(i*.39) for i in range(length*channels)]
            got = unpack(plan.multichannel_coefficients(2,pack(samples),2_000_000,20_000_000))
            for a,b in zip(got,[sum(x*y for x,y in zip(row,samples)) for row in basis]):
                self.assertAlmostEqual(a,b,delta=8e-14)

    def test_admission_and_budgets(self):
        p = StationaryFourierPlan(4,2,2,"boxcar",False,[0,1,2])
        length,_,rows = p.dimensions
        lags = [1.,0.,0.,1.]+[0.]*(4*(length-1))
        c = p.multichannel_covariance(2,pack(lags),1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            real_gaussian_nll(pack([0.]*(2*rows)),c,1_000_000,1_000_000)
        with self.assertRaises(ValueError):
            p.multichannel_covariance(2,pack(lags[:-1]),1_000_000,1_000_000)
        with self.assertRaises(MemoryError):
            p.multichannel_covariance(2,pack(lags),32,1_000_000)
        with self.assertRaises(ValueError):
            p.multichannel_covariance(2,pack(lags),1_000_000,1)
        lags[1]=.5
        with self.assertRaises(ValueError):
            p.multichannel_covariance(2,pack(lags),1_000_000,1_000_000)
        lags[1]=0.
        lags[5]=.9
        lags[6]=.9
        lags[7]=.9
        with self.assertRaises(ValueError):
            p.multichannel_covariance(2,pack(lags),1_000_000,1_000_000)

    def test_absolute_density_distinct_scales(self):
        a,b,d=1e-44,0.25e-26,1e-8
        actual=real_gaussian_nll(pack([.5e-22,-.3e-4]),pack([a,b,b,d]),10000,10000)
        expected=.5*(2*math.log(2*math.pi)+math.log(a)+math.log(d)+math.log(1-.25**2)
                     +(.5**2+.3**2+2*.25*.5*.3)/(1-.25**2))
        self.assertAlmostEqual(actual,expected,delta=2e-13)
