C     Abaqus/Standard companion for TorchFEA USER hyperelastic cards.
C     The exporter supplies two constants for NeoHookeanLnJ (mu,
C     kappa) or three for Gent (mu, Jm, kappa). No state is needed.
      subroutine uhyper(bi1, bi2, aj, u, ui1, ui2, ui3, temp, noel,
     & cmname, jflags, numstatev, statev, numfieldv, fieldv,
     & fieldvinc, numprops, props)
      implicit none
      character*80 cmname
      integer noel, jflags(*), numstatev, numfieldv, numprops
      double precision bi1, bi2, aj, u(2), ui1(3), ui2(6), ui3(6)
      double precision temp, statev(*), fieldv(*), fieldvinc(*)
      double precision props(*), mu, bulk, jm, r, logj
      ui1 = 0.d0
      ui2 = 0.d0
      ui3 = 0.d0
      mu = props(1)
      bulk = props(numprops)
      if (numprops .eq. 2) then
         logj = log(aj)
         u(2) = 0.5d0 * mu * (bi1 - 3.d0)
         u(1) = u(2) + 0.5d0 * bulk * logj**2
         ui1(1) = 0.5d0 * mu
         ui1(3) = bulk * logj / aj
         ui2(3) = bulk * (1.d0 - logj) / aj**2
         ui3(6) = bulk * (2.d0 * logj - 3.d0) / aj**3
      else if (numprops .eq. 3) then
         jm = props(2)
         r = 1.d0 - (bi1 - 3.d0) / jm
         u(2) = -0.5d0 * mu * jm * log(r)
         u(1) = u(2) + 0.5d0 * bulk * (aj - 1.d0)**2
         ui1(1) = 0.5d0 * mu / r
         ui1(3) = bulk * (aj - 1.d0)
         ui2(1) = 0.5d0 * mu / (jm * r**2)
         ui2(3) = bulk
      else
         write(7, *) 'Unexpected TorchFEA USER constants ', cmname
         call xit
      end if
      end
