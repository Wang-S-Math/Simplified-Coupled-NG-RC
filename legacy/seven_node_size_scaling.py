#%%
import numpy as np
from numpy import zeros,ones_like
from numpy import tanh,eye,sin
import matplotlib.pyplot as plt 
from matplotlib.pyplot import plot,figure,cla
import time
rng=np.random.default_rng()
rand=rng.random
from ngrc_lib.lorenz import LorenzOscillator
from ngrc_lib.validpt import Vpt
from ngrc_lib.utils import reshape_features
from ngrc_lib.next_gen_rc import NextGenRC

# --- paths -----------------------------------------------------------------
# This file lives in legacy/; the datasets live in <repo>/data.  Resolving
# paths against the repository root keeps the script runnable from any working
# directory, and adding legacy/ to sys.path makes `ngrc_lib` findable.
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(_HERE, "outputs")
os.makedirs(RESULTS, exist_ok=True)
import sys
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

vpt=Vpt.vpt3
plt.rcParams.update({'font.size': 6.5})
#%% md
# ### next-generation reservoir computer
#%%
xx=np.load(os.path.join(DATA, "llzc7.npz"))
ww1,yy=xx['arr_0'],xx['arr_1'][::2]
xx1=yy[1000:15000]
xx2=yy[15000:20000]
suo=np.ceil(np.max(xx1)+1)
xh1=xx1/suo
xh2=xx2/suo
#%%
A=NextGenRC()
yc1=A.run_all(xh1,dt=1,grla=10**-6.5)
print(vpt(yc1[100:],xh2,0.5))

#%% md
# ### standalone next-generation reservoir computer
#%%
l1,l2=xh1.shape
Sm=int(l2/3)
xh1_rs=reshape_features(xh1)
A=[]
yc2=zeros((1100,3*Sm))
for ii in range(Sm):
    A.append(NextGenRC())
    yc2[:,ii*3:(ii+1)*3]=A[ii].run_all(xh1_rs[ii],dt=1,grla=1e-6)
vpt(yc2[100:,:],xh2,0.5)
alzhishu=np.arange(-2,-9.5,-0.5)
alwhen=10**alzhishu
qstart=100
vpt12=[]
yc=zeros((2100,3*Sm))

#%% md
# ### improved next-generation reservoir computer
#%%
l1,l2=xh1.shape
Sm=int(l2/3)#number of oscillators
xh1_rs=reshape_features(xh1)
cc=[]
for ii in range(Sm):
    zz=[]
    for jj in range(Sm):
        if ww1[ii,jj]>0.01:
            zz.append(jj)
    cc.append(zz)
dLt,dt,start,qstart,grla,n=3,1,80,100,10**-6.5,1000

n_lin=dLt*3
n_quad1=int((n_lin+1)*n_lin/2)
n_quad2=zeros(Sm,dtype=int)
n_lin2=zeros(Sm,dtype=int)
for ii in range(Sm):
    n_lin2[ii]=len(cc[ii])*n_lin
    n_quad2[ii]=n_lin*len(cc[ii])*n_lin
n_total=n_lin+n_lin2+n_quad1+n_quad2+1
RR=[]
for ii in range(Sm):
    RR.append(zeros((l1,n_total[ii])))
for zz in range(Sm):
    olin=np.c_[xh1_rs[zz][start:,:],xh1_rs[zz][start-dt:-dt,:],xh1_rs[zz][start-2*dt:-2*dt,:]]
    RR[zz][start:,:n_lin]=olin
for zz in range(Sm):
    xu=n_lin
    for ij in cc[zz]:
        RR[zz][:,xu:xu+n_lin]=RR[ij][:,:n_lin]
        xu=xu+n_lin
    for ii in range(n_lin):
        for jj in range(ii,n_lin):
            RR[zz][start:,xu]=RR[zz][start:,:n_lin][:,ii]*RR[zz][start:,:n_lin][:,jj]
            xu=xu+1
    for ii in range(n_lin):
        for ij in cc[zz]:
            for jj in range(n_lin):
                RR[zz][:,xu]=RR[zz][:,ii]*RR[ij][:,jj]
                xu=xu+1
    RR[zz][:,xu]=1
qrr=[]
qxx=[]
for ii in range(Sm):
    qrr.append(RR[ii][qstart:-1])
    qxx.append(xh1_rs[ii][qstart+1:])
wout=[]  
A=[] 
rrzhong=[]
for ii in range(Sm):
    rrzhong.append(RR[ii][-1].copy())
    A.append(NextGenRC())
    wout.append(A[ii].solve(qxx[ii],qrr[ii],grla))
n=1000
yc=zeros((Sm,100+n,3))
yc[:,:100]=xh1_rs[:,-100:]
xulie=np.triu_indices(n_lin, k=0, m=None)
# olinhh=zeros((Sm,3*3))
for ii in range(100,100+n):
    for zz in range(Sm):
        yc[zz][ii]=wout[zz]@rrzhong[zz]
    for zz in range(Sm):
        olin=np.r_[yc[zz][ii,:],yc[zz][ii-dt,:],yc[zz][ii-2*dt,:]]
        rrzhong[zz][:n_lin]=olin
    for zz in range(Sm):
        xu=n_lin
        for ij in cc[zz]:
            rrzhong[zz][xu:xu+n_lin]=rrzhong[ij][:n_lin]
            xu=xu+n_lin
        for i1 in range(n_lin):
            for i2 in range(i1,n_lin):
                rrzhong[zz][xu]=rrzhong[zz][i1]*rrzhong[zz][i2]
                xu=xu+1
        for i1 in range(n_lin):
            for ij in cc[zz]:
                for jj in range(n_lin):
                    rrzhong[zz][xu]=rrzhong[zz][i1]*rrzhong[ij][jj]
                    xu=xu+1
        
yct=reshape_features(yc)
print(A[0].wu.max(0),' ', vpt(yct[100:],xh2,0.5))
#%%
plot(yct)
#%% md
# ### comparison figure
#%%
yx2=xx2
ycx1=yc1*suo
ycx2=yc2*suo
ycx3=yct*suo
def plot_prediction_comparison(lwth):
    plt.rcParams.update({'font.size':6.5})
    fig = plt.figure(dpi=300,figsize=(17/2.54,10/2.54))
    l1=600
    l2=800
    ax1=plt.subplot(4,1,1)
    ax1.plot(yx2[:l1,0],'r',label='actual',linewidth=lwth)
    ax1.plot(ycx1[100:l1+100,0],'b',label='NG-RC',linewidth=lwth)
    ax1.plot(ycx2[100:l1+100,0],'g',label='ING-RC',linewidth=lwth)
    ax1.plot(ycx3[100:l1+100,0],'y',label='SCNG-RC',linewidth=lwth)

    # ax1.set_xlabel('t',labelpad=0)
    ax1.set_ylabel(r'$x_1(t)$',labelpad=-2.5)
    # ax1.set_title("(a),comparison",loc='left')
    ax1.set_title("(a)",loc='left',fontsize=7.5,pad=0,x=-0.05,y=0.95)
    ax1.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax1.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    #
    ax2=plt.subplot(4,1,2)
    ax3=plt.subplot(4,1,3)
    ax4=plt.subplot(4,1,4)
    ax2.plot(yx2[:l1,1],'r',label='actual',linewidth=lwth)
    ax2.plot(ycx1[100:l1+100,1],'b',label='NG-RC',linewidth=lwth)
    ax2.plot(ycx2[100:l1+100,1],'g',label='ING-RC',linewidth=lwth)
    ax2.plot(ycx3[100:l1+100,1],'y',label='SCNG-RC',linewidth=lwth)

    ax3.plot(yx2[:l1,2],'r',label='actual',linewidth=lwth)
    ax3.plot(ycx1[100:l1+100,2],'b',label='NG-RC',linewidth=lwth)
    ax3.plot(ycx2[100:l1+100,2],'g',label='ING-RC',linewidth=lwth)
    ax3.plot(ycx3[100:l1+100,2],'y',label='SCNG-RC',linewidth=lwth)

    ax4.plot(yx2[:l1,3],'r',label='actual',linewidth=lwth)
    ax4.plot(ycx1[100:l1+100,3],'b',label='NG-RC',linewidth=lwth)
    ax4.plot(ycx2[100:l1+100,3],'g',label='ING-RC',linewidth=lwth)
    ax4.plot(ycx3[100:l1+100,3],'y',label='SCNG-RC',linewidth=lwth)

    ax2.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax3.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax4.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)


    ax4.set_xlabel('t',labelpad=0)

    ax2.set_ylabel(r'$x_i(t)$',labelpad=-2.5)
    ax3.set_ylabel(r'$x_i(t)$',labelpad=3)
    ax4.set_ylabel(r'$x_i(t)$',labelpad=-2.5)

    ax2.set_title("(b)",loc='left',fontsize=7.5,pad=0,x=-0.05,y=0.95)
    ax3.set_title("(c)",loc='left',fontsize=7.5,pad=0,x=-0.05,y=0.95)
    ax4.set_title("(d)",loc='left',fontsize=7.5,pad=0,x=-0.05,y=0.95)

    # ax1.set_ylim(-15,15)
    # ax3.set_ylim(-20,20)
    # ax4.set_ylim(-20,20)
    ax2.text(0.003,0.9,'NG-RC',color='purple',transform=ax2.transAxes)
    ax3.text(0.003,0.9,'ING-RC',color='purple',transform=ax3.transAxes)
    ax4.text(0.003,0.9,'SCNG-RC',color='purple',transform=ax4.transAxes)

    ax2.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    ax3.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    ax4.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    plt.subplots_adjust(top=0.968,
    bottom=0.078,
    left=0.081,
    right=0.918,
    hspace=0.186,
    wspace=0.205)
    return fig

def plot_prediction_comparison_small(lwth):
    l1=600
    l2=800
    plt.rcParams.update({'font.size':6.5})
    fig = plt.figure(dpi=300,figsize=(8.5/2.54,6.5/2.54))
    ax1=plt.subplot(4,1,1)
    ax1.plot(yx2[:l1,0],'r',label='actual',linewidth=lwth)
    ax1.plot(ycx1[100:l1+100,0],'b',label='NG-RC',linewidth=lwth)
    ax1.plot(ycx2[100:l1+100,0],'g',label='ING-RC',linewidth=lwth)
    ax1.plot(ycx3[100:l1+100,0],'y',label='SCNG-RC',linewidth=lwth)

    # ax1.set_xlabel('t',labelpad=0)
    ax1.set_ylabel(r'$x_1(t)$',labelpad=-2.5)
    # ax1.set_title("(a),comparison",loc='left')

    ax1.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax1.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    #
    ax2=plt.subplot(4,1,2)
    ax3=plt.subplot(4,1,3)
    ax4=plt.subplot(4,1,4)
    ax2.plot(yx2[:l1,1],'r',label='actual',linewidth=lwth)
    ax2.plot(ycx1[100:l1+100,1],'b',label='NG-RC',linewidth=lwth)
    ax2.plot(ycx2[100:l1+100,1],'g',label='ING-RC',linewidth=lwth)
    ax2.plot(ycx3[100:l1+100,1],'y',label='SCNG-RC',linewidth=lwth)

    ax3.plot(yx2[:l1,2],'r',label='actual',linewidth=lwth)
    ax3.plot(ycx1[100:l1+100,2],'b',label='NG-RC',linewidth=lwth)
    ax3.plot(ycx2[100:l1+100,2],'g',label='ING-RC',linewidth=lwth)
    ax3.plot(ycx3[100:l1+100,2],'y',label='SCNG-RC',linewidth=lwth)

    ax4.plot(yx2[:l1,3],'r',label='actual',linewidth=lwth)
    ax4.plot(ycx1[100:l1+100,3],'b',label='NG-RC',linewidth=lwth)
    ax4.plot(ycx2[100:l1+100,3],'g',label='ING-RC',linewidth=lwth)
    ax4.plot(ycx3[100:l1+100,3],'y',label='SCNG-RC',linewidth=lwth)

    ax2.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax3.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)
    ax4.tick_params(axis='both', labelsize=6.5,pad=0.2,length=1)

    # ax2.set_xlabel('t',labelpad=0)
    ax4.set_xlabel('t',labelpad=0)
    ax2.set_yticks([-15,0,15])
    ax4.set_yticks([-10,0,10])
#     ax2.set_ylim(-23,26)
    ax2.set_ylabel(r'$y_1(t)$',labelpad=-2.5)
    ax3.set_ylabel(r'$z_1(t)$',labelpad=3)
    ax4.set_ylabel(r'$x_2(t)$',labelpad=-2.5)

    ax1.set_title("(a)",loc='left',fontsize=7.5,pad=0,x=-0.1,y=0.95)
    ax2.set_title("(b)",loc='left',fontsize=7.5,pad=0,x=-0.1,y=0.95)
    ax3.set_title("(c)",loc='left',fontsize=7.5,pad=0,x=-0.1,y=0.95)
    ax4.set_title("(d)",loc='left',fontsize=7.5,pad=0,x=-0.1,y=0.95)

    ax2.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    ax3.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    ax4.legend(loc='upper left', bbox_to_anchor=(1, 1),prop={'size': 6},
            handletextpad=0.5,borderaxespad=0.2,
            labelspacing=0.2,handlelength=1)
    plt.subplots_adjust(top=0.968,
    bottom=0.078,
    left=0.081,
    right=0.918,
    hspace=0.186,
    wspace=0.205)
    return fig
#%%
fig=plot_prediction_comparison(1)
fig=plot_prediction_comparison_small(0.5)
# fig.savefig('fig7_t.pdf',format='pdf', dpi=300, bbox_inches='tight')
#%%
wucha1=np.abs(yc1[100:1100,:]*suo-xx2[:1000,:])
wucha2=np.abs(yc2[100:1100,:]*suo-xx2[:1000,:])
wucha3=np.abs(yct[100:1100,:]*suo-xx2[:1000,:])
l1,l2=wucha1.shape
llsh=500
vmax1=30
plt.rcParams.update({'font.size':6.5})
# plt.imshow()
fig, axs = plt.subplots(3,1,dpi=300,figsize=(17/2.54,5/2.54))
im = axs[0].imshow(wucha1[:llsh,:].T, cmap='viridis_r',vmax=vmax1,origin='lower',aspect="auto",
                   extent=[0.5, llsh+0.5,0.5, l2+0.5 ])
# cbar = ax1.figure.colorbar(im,ax=axs[0],pad=0.05)
im = axs[1].imshow(wucha2[:llsh,:].T, cmap='viridis_r',vmax=vmax1,origin='lower',aspect="auto",
                   extent=[0.5,llsh+0.5,0.5, l2+0.5 ])
# cbar = ax1.figure.colorbar(im,ax=axs[1],pad=0.05)
im = axs[2].imshow(wucha3[:llsh,:].T, cmap='viridis_r',vmax=vmax1,origin='lower',aspect="auto",
                   extent=[0.5,llsh+0.5,0.5, l2+0.5 ])
# cbar = ax1.figure.colorbar(im,ax=axs[2],pad=0.05)

labelpad1=-0
for ii in range(3):
    axs[ii].set_ylabel(r'dim.',labelpad=labelpad1)
    if ii!=2:
        axs[ii].set_xticks([])
    axs[ii].tick_params(axis='both', labelsize=6.5,pad=0.2,length=2)
    # axs[ii].axis('off')
axs[1].set_xlabel('t',labelpad=0)
axs[0].set_title("(a)",loc='left',va='baseline', fontsize=7.5, pad=0.04,x=-0.06,y=0.94)
axs[1].set_title("(b)",loc='left',va='baseline', fontsize=7.5, pad=0.04,x=-0.06,y=0.94)
axs[2].set_title("(c)",loc='left',va='baseline', fontsize=7.5, pad=0.04,x=-0.06,y=0.94)
plt.subplots_adjust(top=0.967,
bottom=0.113,
left=0.083,
right=0.954,
hspace=0.05,
wspace=0.2)
# plt.tight_layout()
cbar = fig.colorbar(im,ax=axs,pad=0.02)
axs[0].text(2,l2-0.15*l2,'NG-RC',color='purple',fontsize=7.5)
axs[1].text(2,l2-0.15*l2,'ING-RC',color='purple',fontsize=7.5)
axs[2].text(2,l2-0.15*l2,'SCNG-RC',color='purple',fontsize=7.5)
plt.show( bbox_inches='tight')