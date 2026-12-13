import numpy as np
import numba as nb
import numba_stats.voigt

@nb.njit(parallel=True, fastmath=False)
def two_stream(
    B: np.ndarray,             # (Nlay, Nwn)     Planck radiance per wn in layers
    Bs: np.ndarray,            # (Nwn,)          Planck radiance per wn at surface
    tau_int: np.ndarray,       # (Nlay+1, Nwn)   optical depth τ at interfaces (downward-increasing)
    surface_emissivity: np.ndarray, # (Nwn,)          spectral surface emissivity ε(wn)
    D: float                   # diffusivity factor
    ):
    
    Nlay, Nwn = B.shape

    # Allocate outputs at interfaces
    Fdn = np.zeros((Nlay + 1, Nwn), dtype=np.float64)
    Fup  = np.zeros((Nlay + 1, Nwn), dtype=np.float64)
    Fup_atm = np.zeros((Nlay + 1, Nwn), dtype=np.float64)
    Fup_srf = np.zeros((Nlay + 1, Nwn), dtype=np.float64)

    # Scale for 2 stream
    B  = np.pi*B
    Bs = np.pi*Bs
    tau_int = D * tau_int

    # --- Downward sweep (TOA -> surface)
    for k in range(Nlay):
        for i in nb.prange(Nwn):
            # Δτ = τ(k+1) - τ(k); enforce non-negative
            dt = tau_int[k + 1, i] - tau_int[k, i]
            if dt <= 0.0:
                tr = 1.0  # transparent if non-physical negative Δτ is encountered
            else:
                if dt > 700.0:
                    tr = 0.0
                else:
                    tr = np.exp(-dt)
            Fdn[k + 1, i] = B[k, i] + (Fdn[k, i] - B[k, i]) * tr

    # --- Surface boundary (includes reflection from surface if emissivity < 1)
    for i in nb.prange(Nwn):
        eps = surface_emissivity[i]
        Fup[Nlay, i] = eps * Bs[i] + (1.0 - eps) * Fdn[Nlay, i] 

    # --- Upward sweep (surface -> TOA)
    for k in range(Nlay - 1, -1, -1):
        for i in nb.prange(Nwn):
            dt = tau_int[k + 1, i] - tau_int[k, i]
            if dt <= 0.0:
                tr = 1.0
            else:
                if dt > 700.0:
                    tr = 0.0
                else:
                    tr = np.exp(-dt)
            Fup[k, i] = B[k, i] + (Fup[k + 1, i] - B[k,i]) * tr

        # surface contribution to upward flux
        for i in nb.prange(Nwn):
            dt = tau_int[Nlay, i] - tau_int[k, i]
            if dt <= 0.0:
                tr = 1.0
            else:
                if dt > 700.0:
                    tr = 0.0
                else:
                    tr = np.exp(-dt)
            Fup_srf[k, i] = Fup[Nlay, i] * tr

    # downward flux defined negative
    Fdn = -Fdn

    # atmospheric contribution to upward flux
    Fup_atm = Fup - Fup_srf

    return Fup_srf, Fup_atm, Fup, Fdn

@nb.jit(fastmath=False, parallel=True)
def two_stream_v1(B, Bs, tau, D):
    '''
    Integrates 2-stream Schwarzschild equations
    tau is optical depth *at layer interfaces*
    B is source function on layer midpoints (W/m2/steradian/cm-1)
    Bs is surface source function (W/m2/steradian/cm-1)
    Returns fluxes on interfaces, same units as B
    '''
    # scale for 2 stream
    tau = D * tau
    B = np.pi * B
    Bs = np.pi * Bs

    # compute fluxes (on layer interfaces, defined positive upward)
    Np, Nnu = tau.shape
    # -- upward stream, track surface and atmos contributions separately
    Fup_srf = np.zeros((Np, Nnu)) 
    Fup_atm = np.zeros((Np, Nnu))
    for i in range(0, Np-1):
        Fup_srf[i] = Bs*np.exp( -np.abs(tau[i] - tau[-1]) ) # transmissivity between level i and surface
        trans = np.exp( -np.abs(tau[i] - tau[i:]) ) # transmissivity between level i and levels below i
        dtrans = trans[:-1] - trans[1:]
        Fup_atm[i] = (B[i:]*dtrans).sum(axis=0)
    Fup_srf[-1] = Bs
    Fup = Fup_srf + Fup_atm

    # -- downward stream
    Fdown = np.zeros((Np, Nnu))
    for i in nb.prange(1, Np):
        trans = np.exp( -np.abs(tau[i] - tau[:i+1]) ) # transmissivity between level i and levels above i
        dtrans = trans[:-1] - trans[1:] 
        Fdown[i,:] = (B[:i]*dtrans).sum(axis=0)

    return Fup_srf, Fup_atm, Fup, Fdown



# Number of contiguous wavenumber chunks the line-summing kernels split the grid into.
# Each chunk is filled by one thread. The result does not depend on this number.
NCHUNKS = 64

@nb.njit(fastmath=False)
def lines_by_window(i0, Nwin, Ngrid):
    '''
    Grid window [start, end) of each line, Nwin gridpoints either side of gridpoint i0,
    clipped to the grid. Returns the line order that sorts the windows, and start and end
    in that order (both non-decreasing, so np.searchsorted can find the lines whose
    window overlaps a range of gridpoints). The sort is stable, so lines that are already
    sorted keep their order.
    '''
    order = np.argsort(i0, kind='mergesort')
    start = np.empty(len(i0), dtype=np.int64)
    end = np.empty(len(i0), dtype=np.int64)
    for m in range(len(i0)):
        start[m] = max(0, i0[order[m]] - Nwin)
        end[m] = min(Ngrid, i0[order[m]] + Nwin)
    return order, start, end

@nb.jit(fastmath=False, parallel=True)
def heavy_lifting(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):

    # grid parameters
    nu_min = nu[0]
    dnu = nu[1] - nu_min # assumes evenly-spaced nu grid
    Ngrid = len(nu)
    Nwin = int(cutoff/dnu) # half window width in gridpoints
    Np, Nlines = S.shape

    ## # select window (odd no. of points, Nwin gridpoints either side of center)
    ## i0 = int(np.round( (nu_l[i] - nu_min)/dnu) ) # index of window center = gridpoint closest to line
    ## i1 = max(0, i0 - Nwin) # start of window
    ## i2 = min(Ngrid, i0 + Nwin + 1) # end of window
    # select window (even no. of points, Nwin gridpoints either side of line)
    i0 = np.empty(Nlines, dtype=np.int64)
    for i in range(Nlines):
        i0[i] = int( (nu_l[i] - nu_min)/dnu + 1 ) # index of grid point to the right of line
    order, start, end = lines_by_window(i0, Nwin, Ngrid)

    # array to hold output
    kappa = np.zeros((Np, Ngrid), dtype='float')

    # Split the grid into contiguous chunks, one thread per chunk. A thread adds every line
    # whose window overlaps its chunk, on the chunk's own gridpoints only, so no two threads
    # write to the same element of kappa. (Looping over lines in parallel instead loses
    # updates where the windows of lines handled by different threads overlap.)
    Nchunks = min(Ngrid, NCHUNKS)
    chunk_size = (Ngrid + Nchunks - 1)//Nchunks
    for c in nb.prange(Nchunks):
        j1 = c*chunk_size # start of chunk
        j2 = min(Ngrid, j1 + chunk_size) # end of chunk
        if j1 >= j2:
            continue
        first = np.searchsorted(end, j1, side='right') # first line with window end > j1
        last = np.searchsorted(start, j2, side='left') # first line with window start >= j2
        for m in range(first, last):
            i = order[m]
            i1 = max(j1, start[m]) # part of the window inside the chunk
            i2 = min(j2, end[m])
            nu_win = nu[i1:i2] # wavenumbers in window

            # choose where to place the line
            if force_lines_to_grid:
                nu_center = i0[i]*dnu # line centered at central grid point
            else:
                nu_center = nu_l[i] # line at its real center, can be in between grid points
                                    # if lines are thinner than grid resolution dnu, will miss a lot of lines!

            # compute line shape and add to kappa
            for k in range(Np):

                if line_shape == 'lorentz':
                    lineshape = lineshape_lorentz(nu_win - nu_center, gamma[k,i])
                if line_shape == 'pseudovoigt':
                    lineshape = lineshape_pseudovoigt(nu_win - nu_center, alpha[k,i], gamma[k,i])
                if line_shape == 'voigt':
                    lineshape = lineshape_voigt(nu_win - nu_center, alpha[k,i], gamma[k,i])

                if remove_plinth:
                    # plinth is defined from lorentzian shape
                    lineshape -= lineshape_lorentz(cutoff, gamma[k,i])

                # add contribution of line to kappa
                kappa[k,i1:i2] += S[k,i]*lineshape

    return kappa

@nb.jit(fastmath=False)
def heavy_lifting_v1(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):
    # Earlier version of heavy_lifting, which chose the line shape through a lambda.
    # It computed the same sum with the same parallel loop over lines, and so the same
    # lost updates; it now calls heavy_lifting.
    return heavy_lifting(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid)

@nb.njit(fastmath=False, parallel=True) # numba gives ~10x acceleration here!
def heavy_lifting_v2(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):

    # get grid parameters
    nu_min = nu[0]
    dnu = nu[1] - nu_min
    Ngrid = len(nu)
    Nwin = int(cutoff/dnu) # half window width in gridpoints
    Np, Nlines = S.shape

    # array to hold output
    kappa = np.zeros((Np, Ngrid), dtype='float')

    # define lineshape function
    if line_shape == 'lorentz':
        lineshape = lambda nu, alpha, gamma: lineshape_lorentz(nu, gamma) 
    if line_shape == 'pseudovoigt':
        lineshape = lambda nu, alpha, gamma: lineshape_pseudovoigt(nu, alpha, gamma) 
    if line_shape == 'voigt':
        lineshape = lambda nu, alpha, gamma: lineshape_voigt(nu, alpha, gamma) 

    icenter = np.searchsorted(nu, nu_l)
    ileft = np.clip(icenter - Nwin, 0, Ngrid)
    iright = np.clip(icenter + Nwin, 0, Ngrid)
    
    # note: numba prange makes a big difference if used in at least one loop
    # using it in both loops gives no further acceleration
    # swapping order of loops makes no difference
    for i in nb.prange(Nlines):
        i1 = ileft[i]
        i2 = iright[i]
        nu_win = nu[i1:i2] # wavenumbers in window
        # compute line shape and add to kappa
        #for k in nb.prange(Np):
        kappa[:,i1:i2] += S[:,i]*lineshape(nu_win - nu_l[i], alpha[:,i], gamma[:,i])
        if remove_plinth:
            # plinth is defined from lorentzian shape
            kappa[:,i1:i2] -= lineshape_lorentz(cutoff, gamma[:,i])
    return kappa        

@nb.njit(fastmath=False)
def edge_weight(nu, nu_line, i0, dnu):
    '''
    Distance from a line at nu_line to gridpoint i0, the gridpoint to its right, as a
    fraction of the grid spacing; it lies in (0, 1]. For a line beyond either end of the
    grid, i0 is off the grid and its position is extrapolated.
    '''
    if i0 >= 0 and i0 < len(nu):
        nu_right = nu[i0]
    else:
        nu_right = nu[0] + i0*dnu
    return (nu_right - nu_line)/dnu

@nb.njit(fastmath=False, parallel=True) 
def heavy_lifting_with_binning(nu, nu_l, S, gamma, alpha, Nbins_gamma, Nbins_alpha,
                               cutoff, line_shape, remove_plinth):
    
    nu_min = nu[0]
    dnu = nu[1] - nu_min

    gamma_min = gamma.min()
    alpha_min = alpha.min()

    Ngrid = len(nu)
    Np, Nlines = S.shape

    # binning
    def get_bins(x, Nbins):
        bins = np.linspace(x.min(), x.max()*1.01, Nbins + 1)
        delta = bins[1] - bins[0]
        mbins = (bins[1:]+bins[:-1])/2
        return bins, mbins, delta
    bin_edges_gamma, bin_midpts_gamma, dgamma = get_bins(gamma, Nbins_gamma)
    bin_edges_alpha, bin_midpts_alpha, dalpha = get_bins(alpha, Nbins_alpha)

    # precompute line shapes for each value of gamma, alpha bins
    Nwin = int(cutoff/dnu) # half window width in gridpoints
    nu_win = np.arange(-Nwin, Nwin) * dnu # wns for which to compute lineshape; peak (nu=0) is
                                          # at the start of the right-hand block 
    lineshapes_right = np.zeros((Nbins_gamma, Nbins_alpha, len(nu_win)), dtype='float')
    for ig in range(len(bin_midpts_gamma)):
        for ia in range(len(bin_midpts_alpha)):
            if line_shape == 'lorentz':
                lineshapes_right[ig, ia] = lineshape_lorentz(nu_win, bin_midpts_gamma[ig])
            if line_shape == 'pseudovoigt':
                lineshapes_right[ig, ia] = lineshape_pseudovoigt(nu_win, bin_midpts_alpha[ia], bin_midpts_gamma[ig])
            if line_shape == 'voigt':
                lineshapes_right[ig, ia] = lineshape_voigt(nu_win, bin_midpts_alpha[ia], bin_midpts_gamma[ig])
            if remove_plinth:
                # plinth is defined from lorentzian shape
                lineshapes_right[ig, ia] -= lineshape_lorentz(cutoff, bin_midpts_gamma[ig])
    lineshapes_left = lineshapes_right[:,:,::-1]
    
    # array to hold output
    kappa = np.zeros((Np, Ngrid), dtype='float')

    # select grid interval where lineshape will be placed
    i0 = np.empty(Nlines, dtype=np.int64)
    for i in range(Nlines):
        i0[i] = int(np.floor((nu_l[i] - nu_min)/dnu)) + 1 # gridpoint to the right of line
                                                          # line falls between in [i0-1, i0]
    order, start, end = lines_by_window(i0, Nwin, Ngrid)

    # sum over lines, splitting the grid into contiguous chunks, one thread per chunk,
    # so that no two threads write to the same element of kappa (see heavy_lifting)
    Nchunks = min(Ngrid, NCHUNKS)
    chunk_size = (Ngrid + Nchunks - 1)//Nchunks
    for c in nb.prange(Nchunks):
        j1 = c*chunk_size # start of chunk
        j2 = min(Ngrid, j1 + chunk_size) # end of chunk
        if j1 >= j2:
            continue
        first = np.searchsorted(end, j1, side='right') # first line with window end > j1
        last = np.searchsorted(start, j2, side='left') # first line with window start >= j2
        for m in range(first, last):
            i = order[m]
            i1 = start[m] # start
            i2 = end[m] # end

            # distance from line to right-hand gridpoint as fraction of grid spacing
            # gives proportion of lineshape that should come from lineshapes_left
            eps = edge_weight(nu, nu_l[i], i0[i], dnu)

            # catch cases where lineshape window extends beyond ends of grid
            Ninterval = i2 - i1  # no. of lineshape gridpoints on-grid
            offset = 0 # index in lineshape of gridpoint i1
            if Ninterval < len(nu_win):
                if i1 == 0:
                    # interval at start of grid, take right-hand end of lineshape
                    offset = len(nu_win) - Ninterval
                # if interval is at end of grid, take left-hand end of lineshape (offset 0)

            # part of the interval inside the chunk, and the matching part of lineshape
            a = max(j1, i1)
            b = min(j2, i2)
            l1 = offset + a - i1
            l2 = offset + b - i1

            for k in range(Np):

                # pick line shape
                ig = int((gamma[k,i] - gamma_min)/dgamma)
                ia = int((alpha[k,i] - alpha_min)/dalpha)
                lineshape = eps*lineshapes_left[ig,ia,l1:l2] + (1-eps)*lineshapes_right[ig,ia,l1:l2]

                # add contribution of line to kappa
                kappa[k, a:b] += S[k, i]*lineshape

    return kappa

"""
Line shape functions 
"""
@nb.njit(fastmath=False)
def lineshape_gaussian(x, alpha):
    """ 
    Return Gaussian line shape at x with HWHM alpha 
    """
    sigma = alpha/np.sqrt(2*np.log(2)) # HWHM -> std dev
    return np.exp(-(x/sigma)**2/2) / np.sqrt(2*np.pi)/sigma

@nb.njit(fastmath=False)
def lineshape_lorentz(x, gamma):
    """ 
    Return Lorentzian line shape at x with HWHM gamma 
    """
    return gamma/np.pi/(x**2 + gamma**2)

@nb.njit(fastmath=False)
def lineshape_pseudovoigt(x, alpha, gamma):
    """
    Return the pseudo-Voigt line shape at x, linear mixture of Lorentzian component HWHM gamma and Gaussian component HWHM alpha.
    Originally proposedd by Thompson, et al. (1987). J. Appl. Cryst. 20, 79-83.
    See also Ida et al. (2000). J. of Appl. Cryst. 33, 1311-1316.
    """
    # effective half-width
    width = (alpha**5 + 2.69269*gamma*alpha**4 + 2.42843*gamma**2*alpha**3
             + 4.47163*gamma**3*alpha**2 + 0.07842*gamma**4*alpha + gamma**5)**(1./5.)
    # proportion of the profile that should be Lorentzian
    eta = 1.36603*(gamma/width) - 0.47719*(gamma/width)**2 + 0.11116*(gamma/width)**3
    return (1 - eta)*lineshape_gaussian(x, width) + eta*lineshape_lorentz(x, width)

@nb.njit(fastmath=False)
def lineshape_voigt(x, alpha, gamma):
    """
    Return the Voigt line shape at x with Lorentzian component HWHM gamma and Gaussian component HWHM alpha.
    Note the scipy implementations do not work with numba!
    """
    sigma = alpha/np.sqrt(2*np.log(2))
    #return np.real(scipy.special.wofz((x + 1j*gamma)/(sigma*np.sqrt(2))))/(sigma*np.sqrt(2*np.pi))
    #return scipy.special.voigt_profile(x, sigma, gamma)
    return numba_stats.voigt.pdf(x, gamma, 0., sigma)
