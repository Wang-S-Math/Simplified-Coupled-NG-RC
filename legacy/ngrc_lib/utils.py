# -*- coding: utf-8 -*-
import numpy as np
from numpy import zeros,ones_like
# from numpy import tanh,eye,sin
from math import log, exp, sqrt
from collections import defaultdict
def reshape_features(xx1 : np.ndarray,qt=3):
    if xx1.ndim==2:
        l1,l2=xx1.shape
        Sm=int(l2/qt)#number of oscillators
        xx1_rs=zeros((Sm,l1,qt))
        for ii in range(Sm):
            xx1_rs[ii]=xx1[:,ii*qt:(ii+1)*qt]
    elif xx1.ndim==3:
        l1,l2,l3=xx1.shape
        xx1_rs=zeros((l2,l1*l3))
        for ii in range(l1):
            xx1_rs[:,ii*l3:(ii+1)*l3]=xx1[ii]
    return xx1_rs

def reshape_features_inplace(xx1 : np.ndarray,qt=3):
    if xx1.ndim==2:
        l1,l2=xx1.shape
        Sm=int(l2/qt)#number of oscillators
        xx1_rs1=xx1.reshape(l1,Sm,3)
        xx1_rs=np.transpose(xx1_rs1,(1,0,2))
    elif xx1.ndim==3:
        l1,l2,l3=xx1.shape
        xx1_rs1=np.transpose(xx1,(1,0,2))
        xx1_rs=xx1_rs1.reshape(l2,l1*l3)
    return xx1_rs

def solve_sequence(ww1):
    Sm=ww1.shape[0]
    cc=[]
    for ii in range(Sm):
        zz=[]
        for jj in range(Sm):
            if ww1[ii,jj]>0.01:
                zz.append(jj)
        cc.append(zz)
    return cc
def fC(n, m, method='dc'):
    """
    Number of ways to choose m elements from n distinct elements
    C(n, m) = n! / (m! * (n - m)!)
    :param n: int, total number of elements
    :param m: int, number of elements to choose
    :param method: str, one of the listed codes: ['dc', 'dp', 'log', 'prime']
                   - dc: brute-force division - dp: dynamic programming - log: log-based estimate, inexact - prime: prime factorisation
    :return: res, the binomial coefficient
    """
    if method == 'dc':
        # brute-force division; may overflow, the largest Python float is about 1.79e+308
        # time O(n), space O(1)
        nums1, nums2 = 1, 1
        m = min(m, n - m)
        for x in range(1, m + 1):
            nums1 *= x
            nums2 *= x + n - m
        return nums2 // nums1
    elif method == 'dp':
        # dynamic programming, slow
        # time O(nm), space O(mn), reducible to O(m)
        # choosing m of n elements splits into two subproblems:
        # for element i: taking it equals choosing m-1 from the remaining n-1
        # for element i: skipping it equals choosing m from the remaining n-1
        # dp[i][j] = dp[i - 1][j - 1] + dp[i - 1][j]
        # initialisation: C(i,0)=1 for every i, and C(0,j)=0 for j>0
        # traversal order: top to bottom, left to right
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = 1
        for i in range(1, n + 1):
            for j in range(1, min(m + 1, i + 1)):
                dp[i][j] = dp[i - 1][j] + dp[i - 1][j - 1]
        return dp[-1][-1]
    elif method == 'log':
        # log-based estimate, not exact
        # time O(n), space O(1)
        log_value = 0
        m = min(m, n - m)
        for i in range(1, m + 1):
            log_value = log_value + log(n - m + i) - log(i)
        return int(round(exp(log_value), 0))
    elif method == 'prime':
        # prime factorisation
        # time O(n**2), space O(n); looks expensive but primes thin out, so it beats DP in practice
        # C is a non-negative integer; factor numerator and denominator into primes and cancel matching factors
        # no actual division is needed: count each prime and subtract the exponents
        primes = set()
        for i in range(2, n + 1):
            is_prime = True
            for j in range(2, int(sqrt(i)) + 1):
                if i % j == 0:
                    is_prime = False
                    break
            if is_prime:
                primes.add(i)

        n_factors = defaultdict(int)
        m_factors = defaultdict(int)
        m = min(m, n - m)

        for i in range(1, m + 1):
            k = i
            while k not in primes and k > 1:
                for p in primes:
                    if k % p == 0:
                        k = k // p
                        m_factors[p] += 1
                        break
            if k > 1:
                m_factors[k] += 1

            l = n - m + i
            while l not in primes and l > 1:
                for p in primes:
                    if l % p == 0:
                        l = l // p
                        n_factors[p] += 1
                        break
            if l > 1:
                n_factors[l] += 1

        res = 1
        for k, v in n_factors.items():
            res *= k ** (v - m_factors[k])
        return int(res)


if __name__=='__main__':
    """
%timeit xx1_rs = reshape_features(xx1)
%timeit xx1_rs1 = reshape_features_inplace(xx1)
599 µs ± 8.97 µs per loop (mean ± std. dev. of 7 runs, 1,000 loops each)
1.44 µs ± 4.88 ns per loop (mean ± std. dev. of 7 runs, 1,000,000 loops each)

%timeit xh1_flat = reshape_features(xx1_rs)
%timeit xh1_flat1 = reshape_features_inplace(xx1_rs)
653 µs ± 7.5 µs per loop (mean ± std. dev. of 7 runs, 1,000 loops each)
555 µs ± 2.32 µs per loop (mean ± std. dev. of 7 runs, 1,000 loops each)

xx1_rs = reshape_features(xx1)
xx1_rs1 = reshape_features_inplace(xx1)
xx1_rs[0,:10,:]=0
xx1 unchanged
xx1_rs1[0,:10,:]=0
xx1 changed
reshape_features() leaves the source array intact; reshape_features_inplace() mutates it

xh1_flat = reshape_features(xx1_rs)
xh1_flat1 = reshape_features_inplace(xx1_rs)
xh1_flat1[:100]=0
xh1_flat[:100]=0
xx1_rs unchanged
neither reshape_features() nor reshape_features_inplace() appears to mutate the source here

import math
# return the number of permutations
def permutation(n, k):
    return math.perm(n, k)
 
# return the number of combinations
def combination(n, k):
    return math.comb(n, k)

Standard-library itertools:
itertools.permutations(iterable, r=None): r-length permutations drawn from an iterable (e.g. a list, tuple or string).

itertools.combinations(iterable, r=None): likewise, r-length combinations drawn from an iterable (list, tuple, string, ...).






    """