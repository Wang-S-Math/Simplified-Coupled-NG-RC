# -*- coding: utf-8 -*-
"""
Created on Mon Oct 27 10:43:24 2025

@author: lenovo
"""
import numpy as np
from numpy import zeros,ones_like
from numpy import tanh,eye,sin
class NextGenRC():
    def __init__(self):
        self.x1=None
        self.x2=None
        self.out=None
        self.RR=None
        self.out1=None
        self.yy=None
        self.wu=None
        self.yc=None
        self.dt=None
        self.start=None
        self.qstart=None
        self.dLt=None
    def run_all(self,xx1,dLt=3,dt=1,start=90,qstart=100,grla=1e-5,n=1000):
        RR=self.train(xx1,dLt,dt,start)
        wout=self.solve_readout(xx1,RR,qstart,grla)
        rrr=RR[-1].copy()
        yc=self.predict(rrr, wout,n)
        return yc
        
        
    def train(self,xx1,dLt=3,dt=1,start=90):
        self.x1=xx1
        self.dLt=dLt
        self.start=start
        self.dt=dt
        l1,l2=xx1.shape
        self.l2=l2
        self.n_lin=l2*dLt
        self.n_quad1=int((self.n_lin+1)*self.n_lin/2)
        self.n_total=1+self.n_lin+self.n_quad1
        self.RR=zeros((xx1.shape[0],self.n_total))
        if dLt==3:
            olin=np.c_[xx1[start:,:],xx1[start-dt:-dt,:],xx1[start-2*dt:-2*dt,:]]
        elif dLt==2:
            olin=np.c_[xx1[start:,:],xx1[start-dt:-dt,:]]
        else:
            print("not implemented yet")
        self.RR[start:,:self.n_lin]=olin
        zz=self.n_lin
        for ii in range(olin.shape[1]):
            for jj in range(ii,olin.shape[1]):
                self.RR[start:,zz]=olin[:,ii]*olin[:,jj]
                zz=zz+1
        self.RR[start:,zz]=1
        return self.RR
    def solve_readout(self,xx1,RR,qstart=100,grla=1e-5):
        self.qstart=qstart
        self.grla=grla
        qxx=xx1[qstart+1:]
        qRR=RR[qstart:-1]
        wout=self.solve(qxx, qRR,grla)
        return wout
    def solve(self,xx,RR,grla=1e-5):

        wout=xx.T@RR@np.linalg.inv(RR.T@RR+grla*eye(RR.shape[1]))
        # wout=xx.T@RR@np.linalg.pinv(RR.T@RR+grla*eye(RR.shape[1]))
        wout1=None
        self.out=wout
        self.out1=wout1
        self.yy=RR@wout.T
        self.wu=xx-self.yy
        return self.out
    def predict(self,rrr,wout,n=2000):
        yc=zeros((100+n,self.l2))
        yc[:100]=self.x1[-100:]
        xulie=np.triu_indices(self.n_lin, k=0, m=None)
        for ii in range(100,100+n):
            yc[ii]=wout@rrr
            if (yc[ii]>1e5).any() or (yc[ii]<-1e5).any():
                yc[ii:]=1e5
                break
            if self.dLt==3:
                olin=np.r_['1,2,1',yc[ii],yc[ii-self.dt],yc[ii-2*self.dt]]
            elif self.dLt==2:
                olin=np.r_['1,2,1',yc[ii],yc[ii-self.dt]]
            else:
                print("not implemented yet")
            onlin=olin.T@olin
            rr2=onlin[xulie]
            rrr=np.hstack((olin[0],rr2,1))
        self.yc=yc
        return yc


if __name__=='__main__':
    import matplotlib.pyplot as plt 
    from matplotlib.pyplot import plot,figure,cla
    import time
    from ngrc_lib.validpt import Vpt
    vpt=Vpt.vpt3
    xx=np.load('data/llzc7t001h.npz')
    ww1,yy=xx['arr_0'],xx['arr_1']
    xx1=yy[1000:8000]
    xx2=yy[8000:10000]
    xx1=xx1/46
    xx2=xx2/46
    A=NextGenRC()
    yc=A.run_all(xx1,dt=1,grla=1e-6)
    print(vpt(yc[100:],xx2,0.5))
    plot(yc[:,::3])
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        