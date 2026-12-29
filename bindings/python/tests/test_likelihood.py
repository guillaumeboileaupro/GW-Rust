# SPDX-License-Identifier: GPL-3.0-only
import math
import struct
import unittest

from gw_rust_native import complex_averaged_nll, complex_affine_grid_nll


def pack(matrix):
    return b"".join(struct.pack("<dd",complex(x).real,complex(x).imag)
                    for row in matrix for x in row)


def diag(a,b,c):
    return [[a,0,0],[0,b,0],[0,0,c]]


class ComplexLikelihoodTests(unittest.TestCase):
    def test_independent_complex_block_and_physical_scaling(self):
        z=[1+2j,3-1j,2j]
        s=[[a*b.conjugate() for b in z] for a in z]
        model=[[4,1+2j,0],[1-2j,5,0],[0,0,3]]
        expected=math.log(15*3*math.pi**3)+(5*abs(z[0])**2+4*abs(z[1])**2
            -2*(z[0].conjugate()*model[0][1]*z[1]).real)/15+abs(z[2])**2/3
        self.assertAlmostEqual(complex_averaged_nll(pack(s),pack(model),1),expected,delta=2e-14)
        scaled=lambda m:pack([[x*1e-45 for x in row] for row in m])
        self.assertAlmostEqual(complex_averaged_nll(scaled(s),scaled(model),1)-expected,
                               3*math.log(1e-45),delta=2e-12)

    def test_affine_grid_exact_diagonal_and_budget(self):
        bins=7
        observed=pack(diag(2.,3.,1.))*bins
        base=pack(diag(1.,1.,1.))*bins
        component_a=pack(diag(1.,0.,0.))*bins
        component_b=pack(diag(0.,1.,0.))*bins
        a=[0.,1.,2.,3.]
        b=[0.,1.,2.,3.]
        count=8
        required=4*len(observed)+2*len(a)*len(b)*8
        args=(observed,base,component_a,component_b,a,b,count)
        serial=complex_affine_grid_nll(*args,1,required)
        parallel=complex_affine_grid_nll(*args,4,required)
        self.assertEqual(serial,parallel)
        values=[x[0] for x in struct.iter_unpack("<d",serial)]
        expected=[bins*count*(3*math.log(math.pi)+math.log(1+x)+math.log(1+y)
                             +2/(1+x)+3/(1+y)+1) for x in a for y in b]
        for x,y in zip(values,expected,strict=True):
            self.assertAlmostEqual(x,y,delta=2e-12)
        self.assertEqual(values.index(min(values)),6)
        with self.assertRaises(MemoryError):
            complex_affine_grid_nll(*args,4,required-1)

    def test_invalid_non_hermitian_non_psd_and_singular_model(self):
        valid=pack(diag(1,1,1))
        for invalid in ([[1,2,0],[2,1,0],[0,0,1]],[[1,1j,0],[1j,1,0],[0,0,1]],
                        [[1,-.9,-.9],[-.9,1,-.9],[-.9,-.9,1]]):
            with self.assertRaises(ValueError):
                complex_averaged_nll(pack(invalid),valid,1)
        for invalid in (b"",pack([[1]*3]*3),pack(diag(1,float("nan"),1))):
            with self.assertRaises(ValueError):
                complex_averaged_nll(valid,invalid,1)
        with self.assertRaises(ValueError):
            complex_averaged_nll(valid,valid,0)
        with self.assertRaises(TypeError):
            complex_averaged_nll(bytearray(valid),valid,1)
