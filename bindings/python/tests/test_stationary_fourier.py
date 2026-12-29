# SPDX-License-Identifier: GPL-3.0-only
import math
import struct
import unittest
from gw_rust_native import StationaryFourierPlan, real_gaussian_nll


def pack(values):
    return struct.pack("<"+"d"*len(values),*values)


def unpack(b):
    return struct.unpack("<"+"d"*(len(b)//8),b)


class StationaryFourierTests(unittest.TestCase):
    def oracle(self,n,overlap,count,bins,window,detrend,lags):
        step=n-overlap
        length=n+(count-1)*step
        w=[1. if window=="boxcar" else .5-.5*math.cos(2*math.pi*i/n) for i in range(n)]
        norm=math.sqrt(sum(v*v for v in w))
        rows=[]
        for s in range(count):
            for k in bins:
                for imag in (False,) if k==0 or (n%2==0 and k==n//2) else (False,True):
                    row=[w[i]*(-math.sin(2*math.pi*k*i/n) if imag else math.cos(2*math.pi*k*i/n))/norm
                         for i in range(n)]
                    if detrend:
                        mean=sum(row)/n
                        row=[x-mean for x in row]
                    full=[0.]*length
                    full[s*step:s*step+n]=row
                    rows.append(full)
        return rows,[sum(a[i]*b[j]*lags[abs(i-j)] for i in range(length) for j in range(length))
                     for a in rows for b in rows]

    def test_exact_matrix_and_projection(self):
        for n in (7,8):
            for overlap in (0,3):
                for window,detrend in (("boxcar",False),("hann",True)):
                    bins=[1,2,n//2]
                    p=StationaryFourierPlan(n,overlap,3,window,detrend,bins)
                    used,_,rows=p.dimensions
                    lag=[2e-40*(-.7)**i for i in range(used)]
                    a,c=self.oracle(n,overlap,3,bins,window,detrend,lag)
                    cov=unpack(p.covariance(pack(lag),2_000_000,2_000_000))
                    self.assertEqual(len(cov),rows**2)
                    for x,y in zip(c,cov): self.assertAlmostEqual(x/lag[0],y/lag[0],delta=3e-14)
                    data=[1e-20*math.sin(i*.7) for i in range(used)]
                    ref=[sum(x*y for x,y in zip(row,data)) for row in a]
                    coeff=unpack(p.coefficients(pack(data),2_000_000,2_000_000))
                    for x,y in zip(ref,coeff): self.assertAlmostEqual(x/1e-20,y/1e-20,delta=2e-14)

    def test_real_nll_absolute_normalization(self):
        # Independent analytic 2x2 determinant and quadratic, including physical scale.
        a,b,d=2e-44,.6e-44,3e-44
        x,y=1e-22,-.7e-22
        expected=.5*(2*math.log(2*math.pi)+math.log(a*d-b*b)+
                      (d*x*x-2*b*x*y+a*y*y)/(a*d-b*b))
        actual=real_gaussian_nll(pack([x,y]),pack([a,b,b,d]),10000,10000)
        self.assertAlmostEqual(actual,expected,delta=2e-13)
        with self.assertRaises(ValueError):
            real_gaussian_nll(pack([0.,0.]),pack([2.,2.,2.,2.]),10000,10000)

    def test_contract_and_budgets(self):
        p=StationaryFourierPlan(8,4,2,"boxcar",False,[1,2])
        used,_,_=p.dimensions
        lags=pack([1.]+[0.]*(used-1))
        with self.assertRaises(ValueError): p.covariance(lags[:-8],100000,100000)
        with self.assertRaises(MemoryError): p.covariance(lags,1,100000)
        with self.assertRaises(ValueError): p.covariance(lags,100000,1)
        with self.assertRaises(ValueError): p.covariance(pack([1.,.9,-.9]+[0.]*(used-3)),100000,100000)
        self.assertEqual(len(p.moments(p.covariance(lags,100000,100000),100000,100000)),8*(2+4))
