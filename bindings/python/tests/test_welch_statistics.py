# SPDX-License-Identifier: GPL-3.0-only
import math
import cmath
import struct
import unittest
from gw_rust_native import white_welch_relative_covariance


class WelchStatisticsTests(unittest.TestCase):
    def independent_oracle(self,n,overlap,count,bins,window):
        # Direct coefficient matrices spanning the full sample record.
        # Deliberately different implementation from lag/DFT power formula.
        step=n-overlap
        length=n+(count-1)*step
        w=[1. if window=="boxcar" else .5-.5*math.cos(2*math.pi*i/n) for i in range(n)]
        norm=math.sqrt(sum(v*v for v in w))
        rows=[]
        for k in bins:
            segments=[]
            for h in range(count):
                row=[0j]*length
                for i in range(n): row[h*step+i]=w[i]*cmath.exp(-2j*math.pi*k*i/n)/norm
                segments.append(row)
            rows.append(segments)
        return [sum(abs(sum(x*y.conjugate() for x,y in zip(a,b)))**2+
                    abs(sum(x*y for x,y in zip(a,b)))**2 for a in r for b in s)/count**2
                for r in rows for s in rows]

    def test_exact_oracle_odd_even(self):
        for n in (7,8,17):
            for overlap in (0,n//2,n-1):
                for window in ("boxcar","hann"):
                    bins=list(range(n//2+1))
                    raw=white_welch_relative_covariance(n,overlap,4,window,bins,100000,100000)
                    actual=struct.unpack("<"+"d"*len(bins)**2,raw)
                    expected=self.independent_oracle(n,overlap,4,bins,window)
                    for a,b in zip(actual,expected): self.assertAlmostEqual(a,b,delta=2e-14)
    def test_budgets_and_validation(self):
        with self.assertRaises(MemoryError):
            white_welch_relative_covariance(16,8,4,"hann",[1,2],1,10000)
        with self.assertRaises(ValueError):
            white_welch_relative_covariance(16,8,4,"hann",[1,2],10000,1)
        with self.assertRaises(ValueError):
            white_welch_relative_covariance(16,8,4,"hann",[2,1],10000,10000)
