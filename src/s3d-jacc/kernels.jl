# Generated from src/s3d-omp/*.h by src/s3d-jacc/gen_kernels.py; do not edit by hand.
# One function per CUDA kernel; i is the 1-based grid point, n the number of points.

@inline function ratt_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        ALOGT = R(LOG(TEMP))
        TI = R(R(1.0e0)/(TEMP))
        TI2 = R(TI*TI)
        # real TMP
        RF[i + n * Int32(0)] = EXP(R(3.20498617e1) -R(7.25286183e3)*TI)
        RF[i + n * Int32(1)] = EXP(R(1.08197783e1) +R(2.67e0)*ALOGT - R(3.16523284e3)*TI)
        RF[i + n * Int32(2)] = EXP(R(1.9190789e1) +R(1.51e0)*ALOGT - R(1.72603317e3)*TI)
        RF[i + n * Int32(3)] = EXP(R(1.0482906e1) +R(2.4e0)*ALOGT + R(1.06178717e3)*TI)
        RF[i + n * Int32(4)] = R(1.e18)*TI
        RF[i + n * Int32(5)] = EXP(R(3.90385861e1) -R(6.e-1)*ALOGT)
        RF[i + n * Int32(6)] = EXP(R(4.55408762e1) -R(1.25e0)*ALOGT)
        RF[i + n * Int32(7)] = R(5.5e20)*TI2
        RF[i + n * Int32(8)] = R(2.2e22)*TI2
        RF[i + n * Int32(9)] = R(5.e17)*TI
        RF[i + n * Int32(10)] = R(1.2e17)*TI
        RF[i + n * Int32(11)] = EXP(R(4.24761511e1) - R(8.6e-1)*ALOGT)
        RF[i + n * Int32(12)] = EXP(R(4.71503141e1) - R(1.72e0)*ALOGT)
        RF[i + n * Int32(13)] = EXP(R(4.42511034e1) - R(7.6e-1)*ALOGT)
        RF[i + n * Int32(14)] = EXP(R(4.47046282e1) - R(1.24e0)*ALOGT)
        RF[i + n * Int32(15)] = EXP(R(3.19350862e1) - R(3.7e-1)*ALOGT)
        RF[i + n * Int32(16)] = EXP(R(2.90097872e1) - R(3.37658384e2)*TI)
        RF[i + n * Int32(17)] = EXP(R(3.04404238e1) - R(4.12637667e2)*TI)
        RF[i + n * Int32(18)] = EXP(R(3.18908801e1) - R(1.50965e2)*TI)
        RF[i + n * Int32(19)] = R(2.e13)
        RF[i + n * Int32(20)] = EXP(R(3.14683206e1) + R(2.51608334e2)*TI)
        RF[i + n * Int32(21)] = EXP(R(2.55908003e1) + R(8.20243168e2)*TI)
        RF[i + n * Int32(22)] = EXP(R(3.36712758e1) - R(6.03860001e3)*TI)
        RF[i + n * Int32(23)] = EXP(R(1.6308716e1) + R(2.e0)*ALOGT - R(2.61672667e3)*TI)
        RF[i + n * Int32(24)] = EXP(R(2.99336062e1) - R(1.81158e3)*TI)
        RF[i + n * Int32(25)] = EXP(R(1.60803938e1) + R(2.e0)*ALOGT - R(2.01286667e3)*TI)
        RF[i + n * Int32(26)] = EXP(R(2.81906369e1) - R(1.61029334e2)*TI)
        RF[i + n * Int32(27)] = EXP(R(3.39940492e1) - R(4.81075134e3)*TI)
        RF[i + n * Int32(28)] = EXP(R(3.40312786e1) - R(1.50965e3)*TI)
        RF[i + n * Int32(29)] = EXP(R(1.76783433e1) + R(1.228e0)*ALOGT - R(3.52251667e1)*TI)
        RF[i + n * Int32(30)] = EXP(R(1.75767107e1) + R(1.5e0)*ALOGT - R(4.00560467e4)*TI)
        RF[i + n * Int32(31)] = EXP(R(2.85473118e1) - R(2.40537567e4)*TI)
        RF[i + n * Int32(32)] = EXP(R(3.26416564e1) - R(1.18759134e4)*TI)
        RF[i + n * Int32(33)] = R(5.7e13)
        RF[i + n * Int32(34)] = R(3.e13)
        RF[i + n * Int32(35)] = EXP(R(1.85223344e1) + R(1.79e0)*ALOGT - R(8.40371835e2)*TI)
        RF[i + n * Int32(36)] = EXP(R(2.93732401e1) + R(3.79928584e2)*TI)
        RF[i + n * Int32(37)] = R(3.3e13)
        RF[i + n * Int32(38)] = R(5.e13)
        RF[i + n * Int32(39)] = EXP(R(2.88547965e1) - R(3.47219501e2)*TI)
        RF[i + n * Int32(40)] = EXP(R(2.77171988e1) + R(4.8e-1)*ALOGT + R(1.30836334e2)*TI)
        RF[i + n * Int32(41)] = R(7.34e13)
        RF[i + n * Int32(42)] = R(3.e13)
        RF[i + n * Int32(43)] = R(3.e13)
        RF[i + n * Int32(44)] = R(5.e13)
        RF[i + n * Int32(45)] = EXP(R(3.9769885e1) - R(1.e0)*ALOGT - R(8.55468335e3)*TI)
        RF[i + n * Int32(46)] = EXP(R(2.96591694e1) - R(2.01286667e2)*TI)
        RF[i + n * Int32(47)] = EXP(R(3.77576522e1) - R(8.e-1)*ALOGT)
        RF[i + n * Int32(48)] = EXP(R(1.31223634e1) + R(2.e0)*ALOGT - R(3.63825651e3)*TI)
        RF[i + n * Int32(49)] = R(8.e13)
        TMP = R(EXP(R(-7.54825001e2)*TI))
        RF[i + n * Int32(50)] = R(1.056e13) * TMP
        RF[i + n * Int32(51)] = R(2.64e12) * TMP
        RF[i + n * Int32(52)] = R(2.e13)
        RF[i + n * Int32(53)] = EXP(R(1.62403133e1) +R(2.e0)*ALOGT -R(1.50965e3)*TI)
        RF[i + n * Int32(54)] = R(2.e13)
        RF[i + n * Int32(55)] = EXP(R(2.74203001e1) +R(5.e-1)*ALOGT -R(2.26950717e3)*TI)
        RF[i + n * Int32(56)] = R(4.e13)
        RF[i + n * Int32(57)] = R(3.2e13)
        RF[i + n * Int32(58)] = EXP(R(3.03390713e1) -R(3.01930001e2)*TI)
        RF[i + n * Int32(59)] = R(3.e13)
        RF[i + n * Int32(60)] = R(1.5e13)
        RF[i + n * Int32(61)] = R(1.5e13)
        RF[i + n * Int32(62)] = R(3.e13)
        RF[i + n * Int32(63)] = R(7.e13)
        RF[i + n * Int32(64)] = R(2.8e13)
        RF[i + n * Int32(65)] = R(1.2e13)
        RF[i + n * Int32(66)] = R(3.e13)
        RF[i + n * Int32(67)] = R(9.e12)
        RF[i + n * Int32(68)] = R(7.e12)
        RF[i + n * Int32(69)] = R(1.4e13)
        RF[i + n * Int32(70)] = EXP(R(2.7014835e1) + R(4.54e-1)*ALOGT - R(1.30836334e3)*TI)
        RF[i + n * Int32(71)] = EXP(R(2.38587601e1) + R(1.05e0)*ALOGT - R(1.64803459e3)*TI)
        RF[i + n * Int32(72)] = EXP(R(3.12945828e1) - R(1.781387e3)*TI)
        RF[i + n * Int32(73)] = EXP(R(2.19558261e1) + R(1.18e0)*ALOGT + R(2.2493785e2)*TI)
        RF[i + n * Int32(74)] = EXP(R(3.22361913e1) - R(2.01286667e4)*TI)
        TMP = R(EXP( R(-4.02573334e3)*TI))
        RF[i + n * Int32(75)] = R(1.e12) * TMP
        RF[i + n * Int32(126)] = R(5.e13) * TMP
        RF[i + n * Int32(128)] = R(1.e13) * TMP
        RF[i + n * Int32(76)] = EXP(R(3.21806786e1) + R(2.59156584e2)*TI)
        RF[i + n * Int32(77)] = EXP(R(3.70803784e1) - R(6.3e-1)*ALOGT - R(1.92731984e2)*TI)
        RF[i + n * Int32(78)] = R(8.43e13)
        RF[i + n * Int32(79)] = EXP(R(1.78408622e1) + R(1.6e0)*ALOGT - R(2.72743434e3)*TI)
        RF[i + n * Int32(80)] = R(2.501e13)
        RF[i + n * Int32(81)] = EXP(R(3.10595094e1) - R(1.449264e4)*TI)
        RF[i + n * Int32(82)] = EXP(R(2.43067848e1) - R(4.49875701e3)*TI)
        RF[i + n * Int32(83)] = R(1.e12)
        RF[i + n * Int32(84)] = R(1.34e13)
        RF[i + n * Int32(85)] = EXP(R(1.01064284e1) + R(2.47e0)*ALOGT - R(2.60666234e3)*TI)
        RF[i + n * Int32(86)] = R(3.e13)
        RF[i + n * Int32(87)] = R(8.48e12)
        RF[i + n * Int32(88)] = R(1.8e13)
        RF[i + n * Int32(89)] = EXP(R(8.10772006e0) + R(2.81e0)*ALOGT - R(2.94884967e3)*TI)
        RF[i + n * Int32(90)] = R(4.e13)
        TMP = R(EXP(R(2.86833501e2)*TI))
        RF[i + n * Int32(91)] = R(1.2e13) * TMP
        RF[i + n * Int32(106)] = R(1.6e13) * TMP
        RF[i + n * Int32(92)] = EXP(R(3.75927776e1) - R(9.7e-1)*ALOGT - R(3.11994334e2)*TI)
        RF[i + n * Int32(93)] = EXP(R(2.9238457e1) + R(1.e-1)*ALOGT - R(5.33409668e3)*TI)
        RF[i + n * Int32(94)] = R(5.e13)
        RF[i + n * Int32(95)] = R(2.e13)
        RF[i + n * Int32(96)] = R(3.2e13)
        RF[i + n * Int32(97)] = R(1.6e13)
        RF[i + n * Int32(98)] = R(1.e13)
        RF[i + n * Int32(99)] = R(5.e12)
        RF[i + n * Int32(100)] = EXP(R(-2.84796532e1) + R(7.6e0)*ALOGT + R(1.77635484e3)*TI)
        RF[i + n * Int32(101)] = EXP(R(2.03077504e1) + R(1.62e0)*ALOGT - R(5.45486868e3)*TI)
        RF[i + n * Int32(102)] = EXP(R(2.07430685e1) + R(1.5e0)*ALOGT - R(4.32766334e3)*TI)
        RF[i + n * Int32(103)] = EXP(R(1.84206807e1) + R(1.6e0)*ALOGT - R(1.570036e3)*TI)
        RF[i + n * Int32(104)] = R(6.e13)
        RF[i + n * Int32(105)] = EXP(R(1.47156719e1) + R(2.e0)*ALOGT - R(4.16160184e3)*TI)
        RF[i + n * Int32(107)] = R(1.e14)
        RF[i + n * Int32(108)] = R(1.e14)
        RF[i + n * Int32(109)] = EXP(R(2.81010247e1) - R(4.29747034e2)*TI)
        RF[i + n * Int32(110)] = R(5.e13)
        RF[i + n * Int32(111)] = R(3.e13)
        RF[i + n * Int32(112)] = R(1.e13)
        RF[i + n * Int32(113)] = EXP(R(3.43156328e1) - R(5.2e-1)*ALOGT - R(2.55382459e4)*TI)
        RF[i + n * Int32(114)] = EXP(R(1.97713479e1) + R(1.62e0)*ALOGT - R(1.86432818e4)*TI)
        TMP = R(EXP(R(2.e0)*ALOGT - R(9.56111669e2)*TI ))
        RF[i + n * Int32(115)] = R(1.632e7) * TMP
        RF[i + n * Int32(116)] = R(4.08e6) * TMP
        RF[i + n * Int32(117)] = EXP(R(-8.4310155e0) + R(4.5e0)*ALOGT + R(5.03216668e2)*TI)
        RF[i + n * Int32(118)] = EXP(R(-7.6354939e0) + R(4.e0)*ALOGT + R(1.00643334e3)*TI)
        RF[i + n * Int32(119)] = EXP(R(1.61180957e1) + R(2.e0)*ALOGT - R(3.01930001e3)*TI)
        RF[i + n * Int32(120)] = EXP(R(1.27430637e2) - R(1.182e1)*ALOGT - R(1.79799315e4)*TI)
        RF[i + n * Int32(121)] = R(1.e14)
        RF[i + n * Int32(122)] = R(1.e14)
        RF[i + n * Int32(123)] = R(2.e13)
        RF[i + n * Int32(124)] = R(1.e13)
        RF[i + n * Int32(125)] = EXP(R(3.34301138e1) -R(6.e-2)*ALOGT - R(4.27734167e3)*TI)
        RF[i + n * Int32(127)] = EXP(R(2.11287309e1) +R(1.43e0)*ALOGT - R(1.35365284e3)*TI)
        RF[i + n * Int32(129)] = EXP(R(2.81906369e1) -R(6.79342501e2)*TI)
        TMP = R(EXP(R(-1.00643334e3)*TI))
        RF[i + n * Int32(130)] = R(7.5e12) * TMP
        RF[i + n * Int32(151)] = R(1.e13) * TMP
        RF[i + n * Int32(185)] = R(2.e13) * TMP
        RF[i + n * Int32(131)] = EXP(R(2.94360258e1) + R(2.7e-1)*ALOGT - R(1.40900667e2)*TI)
        RF[i + n * Int32(132)] = R(3.e13)
        RF[i + n * Int32(133)] = R(6.e13)
        RF[i + n * Int32(134)] = R(4.8e13)
        RF[i + n * Int32(135)] = R(4.8e13)
        RF[i + n * Int32(136)] = R(3.011e13)
        RF[i + n * Int32(137)] = EXP(R(1.41081802e1) +R(1.61e0)*ALOGT +R(1.9293327e2)*TI)
        RF[i + n * Int32(138)] = EXP(R(2.64270483e1) +R(2.9e-1)*ALOGT -R(5.53538334e0)*TI)
        RF[i + n * Int32(139)] = EXP(R(3.83674178e1) -R(1.39e0)*ALOGT -R(5.08248834e2)*TI)
        RF[i + n * Int32(140)] = R(1.e13)
        RF[i + n * Int32(141)] = EXP(R(2.32164713e1) + R(2.99917134e2)*TI)
        RF[i + n * Int32(142)] = R(9.033e13)
        RF[i + n * Int32(143)] = R(3.92e11)
        RF[i + n * Int32(144)] = R(2.5e13)
        RF[i + n * Int32(145)] = EXP(R(5.56675073e1) - R(2.83e0)*ALOGT - R(9.36888792e3)*TI)
        RF[i + n * Int32(146)] = EXP(R(9.64601125e1) - R(9.147e0)*ALOGT - R(2.36008617e4)*TI)
        RF[i + n * Int32(147)] = R(1.e14)
        RF[i + n * Int32(148)] = R(9.e13)
        TMP = R(EXP(R(-2.01286667e3)*TI))
        RF[i + n * Int32(149)] = R(2.e13) * TMP
        RF[i + n * Int32(150)] = R(2.e13) * TMP
        RF[i + n * Int32(152)] = R(1.4e11)
        RF[i + n * Int32(153)] = R(1.8e10)
        RF[i + n * Int32(154)] = EXP(R(2.97104627e1) + R(4.4e-1)*ALOGT - R(4.46705436e4)*TI)
        RF[i + n * Int32(155)] = EXP(R(2.77079822e1) + R(4.54e-1)*ALOGT - R(9.15854335e2)*TI)
        RF[i + n * Int32(156)] = EXP(R(1.77414365e1) + R(1.93e0)*ALOGT - R(6.51665585e3)*TI)
        RF[i + n * Int32(157)] = EXP(R(1.65302053e1) + R(1.91e0)*ALOGT - R(1.88203034e3)*TI)
        TMP = R(EXP( R(1.83e0)*ALOGT - R(1.10707667e2)*TI ))
        RF[i + n * Int32(158)] = R(1.92e7) * TMP
        RF[i + n * Int32(159)] = R(3.84e5) * TMP
        RF[i + n * Int32(160)] = EXP(R(1.50964444e1) + R(2.e0)*ALOGT - R(1.25804167e3)*TI)
        RF[i + n * Int32(161)] = EXP(R(3.13734413e1) - R(3.05955734e4)*TI)
        RF[i + n * Int32(162)] = EXP(R(2.83241683e1) - R(7.04503335e3)*TI)
        RF[i + n * Int32(163)] = EXP(R(1.61180957e1) + R(2.e0)*ALOGT - R(4.02573334e3)*TI)
        RF[i + n * Int32(164)] = EXP(R(3.06267534e1) - R(3.01930001e3)*TI)
        RF[i + n * Int32(165)] = R(5.e13)
        RF[i + n * Int32(166)] = R(5.e13)
        RF[i + n * Int32(167)] = EXP(R(1.23327053e1) + R(2.e0)*ALOGT - R(4.62959334e3)*TI)
        RF[i + n * Int32(168)] = EXP(R(2.65223585e1) - R(3.87476834e3)*TI)
        RF[i + n * Int32(169)] = EXP(R(4.07945264e1) - R(9.9e-1)*ALOGT - R(7.95082335e2)*TI)
        RF[i + n * Int32(170)] = R(2.e12)
        RF[i + n * Int32(171)] = R(1.604e13)
        RF[i + n * Int32(172)] = R(8.02e13)
        RF[i + n * Int32(173)] = R(2.e10)
        RF[i + n * Int32(174)] = R(3.e11)
        RF[i + n * Int32(175)] = R(3.e11)
        RF[i + n * Int32(176)] = R(2.4e13)
        RF[i + n * Int32(177)] = EXP(R(2.28865889e1) - R(4.90133034e2)*TI)
        RF[i + n * Int32(178)] = R(1.2e14)
        RF[i + n * Int32(179)] = EXP(R(1.85604427e1) + R(1.9e0)*ALOGT - R(3.78922151e3)*TI)
        RF[i + n * Int32(180)] = EXP(R(1.83130955e1) + R(1.92e0)*ALOGT - R(2.86330284e3)*TI)
        RF[i + n * Int32(181)] = EXP(R(1.50796373e1) + R(2.12e0)*ALOGT - R(4.37798501e2)*TI)
        RF[i + n * Int32(182)] = EXP(R(3.13199006e1) + R(2.76769167e2)*TI)
        RF[i + n * Int32(183)] = EXP(R(1.56303353e1) + R(1.74e0)*ALOGT - R(5.25861418e3)*TI)
        RF[i + n * Int32(184)] = R(2.e14)
        RF[i + n * Int32(186)] = R(2.66e12)
        RF[i + n * Int32(187)] = R(6.6e12)
        RF[i + n * Int32(188)] = R(6.e13)
        RF[i + n * Int32(189)] = EXP(R(3.02187852e1) -R(1.64083859e3)*TI)
        RF[i + n * Int32(190)] = EXP(R(5.11268757e1) -R(2.39e0)*ALOGT - R(5.62596234e3)*TI)
        RF[i + n * Int32(191)] = EXP(R(1.20435537e1) +R(2.5e0)*ALOGT - R(1.2530095e3)*TI)
        RF[i + n * Int32(192)] = EXP(R(1.86030023e1) +R(1.65e0)*ALOGT - R(1.6455185e2)*TI)
        RF[i + n * Int32(193)] = EXP(R(1.73708586e1) +R(1.65e0)*ALOGT + R(4.89126601e2)*TI)
        RF[i + n * Int32(194)] = EXP(R(2.59162227e1) +R(7.e-1)*ALOGT - R(2.95891401e3)*TI)
        RF[i + n * Int32(195)] = EXP(R(1.49469127e1) +R(2.e0)*ALOGT + R(1.49958567e2)*TI)
        RF[i + n * Int32(196)] = EXP(R(9.16951838e0) +R(2.6e0)*ALOGT - R(6.99974385e3)*TI)
        RF[i + n * Int32(197)] = EXP(R(7.8845736e-1) +R(3.5e0)*ALOGT - R(2.85575459e3)*TI)
        RF[i + n * Int32(198)] = EXP(R(5.65703751e1) -R(2.92e0)*ALOGT - R(6.29272443e3)*TI)
        RF[i + n * Int32(199)] = R(1.8e12)
        RF[i + n * Int32(200)] = R(9.6e13)
        RF[i + n * Int32(201)] = R(2.4e13)
        RF[i + n * Int32(202)] = R(9.e10)
        RF[i + n * Int32(203)] = R(2.4e13)
        RF[i + n * Int32(204)] = R(1.1e13)
        RF[i + n * Int32(205)] = EXP(R(7.50436995e1) -R(5.22e0)*ALOGT -R(9.93701954e3)*TI)
    end
    return nothing
end

@inline function rdsmh_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        TLOG = R(LOG((TEMP)))
        TI = R(R(1.0e0)/(TEMP))
        TN1 = R(TLOG - R(1.0))
        if (TEMP) > R(1.0e3)
            EG[i + n * Int32(0)] = EXP(R(-3.20502331e+00) + R(9.50158922e+02)*TI + R(3.33727920e+00)*TN1 + polyx(TEMP, R(-2.47012365e-05), R(8.32427963e-08), R(-1.49638662e-11), R(1.00127688e-15)))
            EG[i + n * Int32(1)] = EXP(R(-4.46682914e-01) - R(2.54736599e+04)*TI + R(2.50000001e+00)*TN1 + polyx(TEMP, R(-1.15421486e-11), R(2.69269913e-15), R(-3.94596029e-19), R(2.49098679e-23)))
            EG[i + n * Int32(2)] = EXP(R(4.78433864e+00) - R(2.92175791e+04)*TI + R(2.56942078e+00)*TN1 + polyx(TEMP, R(-4.29870569e-05), R(6.99140982e-09), R(-8.34814992e-13), R(6.14168455e-17)))
            EG[i + n * Int32(3)] = EXP(R(5.45323129e+00) + R(1.08845772e+03)*TI + R(3.28253784e+00)*TN1 + polyx(TEMP, R(7.41543770e-04), R(-1.26327778e-07), R(1.74558796e-11), R(-1.08358897e-15)))
            EG[i + n * Int32(4)] = EXP(R(4.47669610e+00) - R(3.85865700e+03)*TI + R(3.09288767e+00)*TN1 + polyx(TEMP, R(2.74214858e-04), R(2.10842047e-08), R(-7.32884630e-12), R(5.87061880e-16)))
            EG[i + n * Int32(5)] = EXP(R(4.96677010e+00) + R(3.00042971e+04)*TI + R(3.03399249e+00)*TN1 + polyx(TEMP, + R(1.08845902e-03), R(-2.73454197e-08), R(-8.08683225e-12), R(8.41004960e-16)))
            EG[i + n * Int32(6)] = EXP(R(3.78510215e+00) - R(1.11856713e+02)*TI + R(4.01721090e+00)*TN1 + polyx(TEMP, + R(1.11991007e-03), R(-1.05609692e-07), + R(9.52053083e-12), R(-5.39542675e-16)))
            EG[i + n * Int32(7)] = EXP(R(2.91615662e+00) + R(1.78617877e+04)*TI + R(4.16500285e+00)*TN1 + polyx(TEMP, + R(2.45415847e-03), R(-3.16898708e-07), + R(3.09321655e-11), R(-1.43954153e-15)))
            EG[i + n * Int32(8)] = EXP(R(5.48497999e+00) - R(7.10124364e+04)*TI + R(2.87846473e+00)*TN1 + polyx(TEMP, + R(4.85456841e-04), R(2.40742758e-08), R(-1.08906541e-11), R(8.80396915e-16)))
            EG[i + n * Int32(9)] = EXP(R(6.17119324e+00) - R(4.62636040e+04)*TI + R(2.87410113e+00)*TN1 + polyx(TEMP, + R(1.82819646e-03), R(-2.34824328e-07), + R(2.16816291e-11), R(-9.38637835e-16)))
            EG[i + n * Int32(10)] = EXP(R(8.62650169e+00) - R(5.09259997e+04)*TI + R(2.29203842e+00)*TN1 + polyx(TEMP, + R(2.32794319e-03), R(-3.35319912e-07), + R(3.48255000e-11), R(-1.69858183e-15)))
            EG[i + n * Int32(11)] = EXP(R(8.48007179e+00) - R(1.67755843e+04)*TI + R(2.28571772e+00)*TN1 + polyx(TEMP, + R(3.61995018e-03), R(-4.97857247e-07), + R(4.96403870e-11), R(-2.33577197e-15)))
            EG[i + n * Int32(12)] = EXP(R(1.84373180e+01) + R(9.46834459e+03)*TI + R(7.48514950e-02)*TN1 + polyx(TEMP, + R(6.69547335e-03), R(-9.55476348e-07), + R(1.01910446e-10), R(-5.09076150e-15)))
            EG[i + n * Int32(13)] = EXP(R(7.81868772e+00) + R(1.41518724e+04)*TI + R(2.71518561e+00)*TN1 + polyx(TEMP, + R(1.03126372e-03), R(-1.66470962e-07), + R(1.91710840e-11), R(-1.01823858e-15)))
            EG[i + n * Int32(14)] = EXP(R(2.27163806e+00) + R(4.87591660e+04)*TI + R(3.85746029e+00)*TN1 + polyx(TEMP, + R(2.20718513e-03), R(-3.69135673e-07), + R(4.36241823e-11), R(-2.36042082e-15)))
            EG[i + n * Int32(15)] = EXP(R(9.79834492e+00) - R(4.01191815e+03)*TI + R(2.77217438e+00)*TN1 + polyx(TEMP, + R(2.47847763e-03), R(-4.14076022e-07), + R(4.90968148e-11), R(-2.66754356e-15)))
            EG[i + n * Int32(16)] = EXP(R(1.36563230e+01) + R(1.39958323e+04)*TI + R(1.76069008e+00)*TN1 + polyx(TEMP, + R(4.60000041e-03), R(-7.37098022e-07), + R(8.38676767e-11), R(-4.41927820e-15)))
            EG[i + n * Int32(17)] = EXP(R(2.92957500e+00) - R(1.27832520e+02)*TI + R(3.77079900e+00)*TN1 + polyx(TEMP, + R(3.93574850e-03), R(-4.42730667e-07), + R(3.28702583e-11), R(-1.05630800e-15)))
            EG[i + n * Int32(18)] = EXP(R(-1.23028121e+00) - R(2.59359992e+04)*TI + R(4.14756964e+00)*TN1 + polyx(TEMP, + R(2.98083332e-03), R(-3.95491420e-07), + R(3.89510143e-11), R(-1.80617607e-15)))
            EG[i + n * Int32(19)] = EXP(R(6.40237010e-01) - R(4.83166880e+04)*TI + R(4.27803400e+00)*TN1 + polyx(TEMP, + R(2.37814020e-03), R(-2.71683483e-07), + R(2.12190050e-11), R(-7.44318950e-16)))
            EG[i + n * Int32(20)] = EXP(R(7.78732378e+00) - R(3.46128739e+04)*TI + R(3.01672400e+00)*TN1 + polyx(TEMP, + R(5.16511460e-03), R(-7.80137248e-07), + R(8.48027400e-11), R(-4.31303520e-15)))
            EG[i + n * Int32(21)] = EXP(R(1.03053693e+01) - R(4.93988614e+03)*TI + R(2.03611116e+00)*TN1 + polyx(TEMP, + R(7.32270755e-03), R(-1.11846319e-06), + R(1.22685769e-10), R(-6.28530305e-15)))
            EG[i + n * Int32(22)] = EXP(R(1.34624343e+01) - R(1.28575200e+04)*TI + R(1.95465642e+00)*TN1 + polyx(TEMP, + R(8.69863610e-03), R(-1.33034445e-06), + R(1.46014741e-10), R(-7.48207880e-15)))
            EG[i + n * Int32(23)] = EXP(R(1.51156107e+01) + R(1.14263932e+04)*TI + R(1.07188150e+00)*TN1 + polyx(TEMP, + R(1.08426339e-02), R(-1.67093445e-06), + R(1.84510001e-10), R(-9.50014450e-15)))
            EG[i + n * Int32(24)] = EXP(R(-3.93025950e+00) - R(1.93272150e+04)*TI + R(5.62820580e+00)*TN1 + polyx(TEMP, + R(2.04267005e-03), R(-2.65575783e-07), + R(2.38550433e-11), R(-9.70391600e-16)))
            EG[i + n * Int32(25)] = EXP(R(6.32247205e-01) + R(7.55105311e+03)*TI + R(4.51129732e+00)*TN1 + polyx(TEMP, + R(4.50179872e-03), R(-6.94899392e-07), + R(7.69454902e-11), R(-3.97419100e-15)))
            EG[i + n * Int32(26)] = EXP(R(-5.03208790e+00) - R(4.90321780e+02)*TI + R(5.97566990e+00)*TN1 + polyx(TEMP, + R(4.06529570e-03), R(-4.57270750e-07), + R(3.39192008e-11), R(-1.08800855e-15)))
            EG[i + n * Int32(27)] = EXP(R(-3.48079170e+00) + R(2.25931220e+04)*TI + R(5.40411080e+00)*TN1 + polyx(TEMP, + R(5.86152950e-03), R(-7.04385617e-07), + R(5.69770425e-11), R(-2.04924315e-15)))
            EG[i + n * Int32(28)] = EXP(R(-1.12430500e+01) - R(1.74824490e+04)*TI + R(6.50078770e+00)*TN1 + polyx(TEMP, + R(7.16236550e-03), R(-9.46360533e-07), + R(9.23400083e-11), R(-4.51819435e-15)))
            EG[i + n * Int32(29)] = EXP(R(-1.33133500e+01) + R(9.23570300e+02)*TI + R(6.73225700e+00)*TN1 + polyx(TEMP, + R(7.45417000e-03), R(-8.24983167e-07), + R(6.01001833e-11), R(-1.88310200e-15)))
            EG[i + n * Int32(30)] = EXP(R(-1.55152970e+01) - R(7.97622360e+03)*TI + R(7.70974790e+00)*TN1 + polyx(TEMP, + R(8.01574250e-03), R(-8.78670633e-07), + R(6.32402933e-11), R(-1.94313595e-15)))
        else
            EG[i + n * Int32(0)] = EXP(R(6.83010238e-01) + R(9.17935173e+02)*TI + R(2.34433112e+00)*TN1 + polyx(TEMP, + R(3.99026037e-03), R(-3.24635850e-06), + R(1.67976745e-09), R(-3.68805881e-13)))
            EG[i + n * Int32(1)] = EXP(R(-4.46682853e-01) - R(2.54736599e+04)*TI + R(2.50000000e+00)*TN1 + polyx(TEMP, + R(3.52666409e-13), R(-3.32653273e-16), + R(1.91734693e-19), R(-4.63866166e-23)))
            EG[i + n * Int32(2)] = EXP(R(2.05193346e+00) - R(2.91222592e+04)*TI + R(3.16826710e+00)*TN1 + polyx(TEMP, R(-1.63965942e-03), R(1.10717733e-06), R(-5.10672187e-10), R(1.05632986e-13)))
            EG[i + n * Int32(3)] = EXP(R(3.65767573e+00) + R(1.06394356e+03)*TI + R(3.78245636e+00)*TN1 + polyx(TEMP, R(-1.49836708e-03), R(1.64121700e-06), R(-8.06774591e-10), R(1.62186419e-13)))
            EG[i + n * Int32(4)] = EXP(R(-1.03925458e-01) - R(3.61508056e+03)*TI + R(3.99201543e+00)*TN1 + polyx(TEMP, R(-1.20065876e-03), R(7.69656402e-07), R(-3.23427778e-10), R(6.82057350e-14)))
            EG[i + n * Int32(5)] = EXP(R(-8.49032208e-01) + R(3.02937267e+04)*TI + R(4.19864056e+00)*TN1 + polyx(TEMP, R(-1.01821705e-03), R(1.08673369e-06), R(-4.57330885e-10), R(8.85989085e-14)))
            EG[i + n * Int32(6)] = EXP(R(3.71666245e+00) - R(2.94808040e+02)*TI + R(4.30179801e+00)*TN1 + polyx(TEMP, R(-2.37456025e-03), R(3.52638152e-06), R(-2.02303245e-09), R(4.64612562e-13)))
            EG[i + n * Int32(7)] = EXP(R(3.43505074e+00) + R(1.77025821e+04)*TI + R(4.27611269e+00)*TN1 + polyx(TEMP, R(-2.71411208e-04), R(2.78892835e-06), R(-1.79809011e-09), R(4.31227182e-13)))
            EG[i + n * Int32(8)] = EXP(R(2.08401108e+00) - R(7.07972934e+04)*TI + R(3.48981665e+00)*TN1 + polyx(TEMP, + R(1.61917771e-04), R(-2.81498442e-07), + R(2.63514439e-10), R(-7.03045335e-14)))
            EG[i + n * Int32(9)] = EXP(R(1.56253185e+00) - R(4.60040401e+04)*TI + R(3.76267867e+00)*TN1 + polyx(TEMP, + R(4.84436072e-04), R(4.65816402e-07), R(-3.20909294e-10), R(8.43708595e-14)))
            EG[i + n * Int32(10)] = EXP(R(-7.69118967e-01) - R(5.04968163e+04)*TI + R(4.19860411e+00)*TN1 + polyx(TEMP, R(-1.18330710e-03), R(1.37216037e-06), R(-5.57346651e-10), R(9.71573685e-14)))
            EG[i + n * Int32(11)] = EXP(R(1.60456433e+00) - R(1.64449988e+04)*TI + R(3.67359040e+00)*TN1 + polyx(TEMP, + R(1.00547588e-03), R(9.55036427e-07), R(-5.72597854e-10), R(1.27192867e-13)))
            EG[i + n * Int32(12)] = EXP(R(-4.64130376e+00) + R(1.02466476e+04)*TI + R(5.14987613e+00)*TN1 + polyx(TEMP, R(-6.83548940e-03), R(8.19667665e-06), R(-4.03952522e-09), R(8.33469780e-13)))
            EG[i + n * Int32(13)] = EXP(R(3.50840928e+00) + R(1.43440860e+04)*TI + R(3.57953347e+00)*TN1 + polyx(TEMP, R(-3.05176840e-04), R(1.69469055e-07), + R(7.55838237e-11), R(-4.52212249e-14)))
            EG[i + n * Int32(14)] = EXP(R(9.90105222e+00) + R(4.83719697e+04)*TI + R(2.35677352e+00)*TN1 + polyx(TEMP, + R(4.49229839e-03), R(-1.18726045e-06), + R(2.04932518e-10), R(-7.18497740e-15)))
            EG[i + n * Int32(15)] = EXP(R(3.39437243e+00) - R(3.83956496e+03)*TI + R(4.22118584e+00)*TN1 + polyx(TEMP, R(-1.62196266e-03), R(2.29665743e-06), R(-1.10953411e-09), R(2.16884433e-13)))
            EG[i + n * Int32(16)] = EXP(R(6.02812900e-01) + R(1.43089567e+04)*TI + R(4.79372315e+00)*TN1 + polyx(TEMP, R(-4.95416685e-03), R(6.22033347e-06), R(-3.16071051e-09), R(6.58863260e-13)))
            EG[i + n * Int32(17)] = EXP(R(1.31521770e+01) - R(9.78601100e+02)*TI + R(2.10620400e+00)*TN1 + polyx(TEMP, + R(3.60829750e-03), R(8.89745333e-07), R(-6.14803000e-10), R(1.03780500e-13)))
            EG[i + n * Int32(18)] = EXP(R(1.39397051e+01) - R(2.64289807e+04)*TI + R(8.08681094e-01)*TN1 + polyx(TEMP, + R(1.16807815e-02), R(-5.91953025e-06), + R(2.33460364e-09), R(-4.25036487e-13)))
            EG[i + n * Int32(19)] = EXP(R(5.92039100e+00) - R(4.86217940e+04)*TI + R(3.28154830e+00)*TN1 + polyx(TEMP, + R(3.48823955e-03), R(-3.97587400e-07), R(-1.00870267e-10), R(4.90947725e-14)))
            EG[i + n * Int32(20)] = EXP(R(8.51054025e+00) - R(3.48598468e+04)*TI + R(3.21246645e+00)*TN1 + polyx(TEMP, + R(7.57395810e-04), R(4.32015687e-06), R(-2.98048206e-09), R(7.35754365e-13)))
            EG[i + n * Int32(21)] = EXP(R(4.09733096e+00) - R(5.08977593e+03)*TI + R(3.95920148e+00)*TN1 + polyx(TEMP, R(-3.78526124e-03), R(9.51650487e-06), R(-5.76323961e-09), R(1.34942187e-12)))
            EG[i + n * Int32(22)] = EXP(R(4.70720924e+00) - R(1.28416265e+04)*TI + R(4.30646568e+00)*TN1 + polyx(TEMP, R(-2.09329446e-03), R(8.28571345e-06), R(-4.99272172e-09), R(1.15254502e-12)))
            EG[i + n * Int32(23)] = EXP(R(2.66682316e+00) + R(1.15222055e+04)*TI + R(4.29142492e+00)*TN1 + polyx(TEMP, R(-2.75077135e-03), R(9.99063813e-06), R(-5.90388571e-09), R(1.34342886e-12)))
            EG[i + n * Int32(24)] = EXP(R(1.24904170e+01) - R(2.00594490e+04)*TI + R(2.25172140e+00)*TN1 + polyx(TEMP, + R(8.82751050e-03), R(-3.95485017e-06), + R(1.43964658e-09), R(-2.53324055e-13)))
            EG[i + n * Int32(25)] = EXP(R(1.22156480e+01) + R(7.04291804e+03)*TI + R(2.13583630e+00)*TN1 + polyx(TEMP, + R(9.05943605e-03), R(-2.89912457e-06), + R(7.78664640e-10), R(-1.00728807e-13)))
            EG[i + n * Int32(26)] = EXP(R(9.57145350e+00) - R(1.52147660e+03)*TI + R(3.40906240e+00)*TN1 + polyx(TEMP, + R(5.36928700e-03), R(3.15248750e-07), + R(5.96548592e-10), R(1.43369255e-13)))
            EG[i + n * Int32(27)] = EXP(R(4.10301590e+00) + R(2.15728780e+04)*TI + R(4.72945950e+00)*TN1 + polyx(TEMP, R(-1.59664290e-03), R(7.92248683e-06), R(-4.78821758e-09), R(1.09655560e-12)))
            EG[i + n * Int32(28)] = EXP(R(1.71732140e+01) - R(1.92456290e+04)*TI + R(1.36318350e+00)*TN1 + polyx(TEMP, + R(9.90691050e-03), R(2.08284333e-06), R(-2.77962958e-09), R(7.92328550e-13)))
            EG[i + n * Int32(29)] = EXP(R(1.61453400e+01) - R(1.07482600e+03)*TI + R(1.49330700e+00)*TN1 + polyx(TEMP, R(1.04625900e-02), R(7.47799000e-07), R(-1.39076000e-09), R(3.57907300e-13)))
            EG[i + n * Int32(30)] = EXP(R(2.11360340e+01) - R(1.03123460e+04)*TI + R(1.04911730e+00)*TN1 + polyx(TEMP, R(1.30044865e-02), R(3.92375267e-07), R(-1.63292767e-09), R(4.68601035e-13)))
        end
    end
    return nothing
end

@inline function gr_base_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        PRES = R(P[i]*pconv)
        SMALL = R(R(floatmin(Float32)))
        # real SUM, ctmp
        SUM = R(0.0f0)
        ctmp = R(Y[i + n * Int32(0)] * R(4.96046521e-1)); C[i + n * Int32(0)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(1)] * R(9.92093043e-1)); C[i + n * Int32(1)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(2)] * R(6.25023433e-2)); C[i + n * Int32(2)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(3)] * R(3.12511716e-2)); C[i + n * Int32(3)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(4)] * R(5.87980383e-2)); C[i + n * Int32(4)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(5)] * R(5.55082499e-2)); C[i + n * Int32(5)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(6)] * R(3.02968146e-2)); C[i + n * Int32(6)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(7)] * R(2.93990192e-2)); C[i + n * Int32(7)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(8)] * R(6.65112065e-2)); C[i + n * Int32(8)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(9)]* R(6.23323639e-2)); C[i + n * Int32(9)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(10)]* R(3.57008335e-2)); C[i + n * Int32(10)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(11)]* R(2.27221341e-2)); C[i + n * Int32(11)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(12)]* R(3.33039255e-2)); C[i + n * Int32(12)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(13)]* R(3.84050525e-2)); C[i + n * Int32(13)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(14)]* R(3.56453112e-2)); C[i + n * Int32(14)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(15)]* R(3.32556033e-2)); C[i + n * Int32(15)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(16)]* R(2.4372606e-2)); C[i + n * Int32(16)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(17)]* R(2.37882046e-2)); C[i + n * Int32(17)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(18)]* R(2.26996304e-2)); C[i + n * Int32(18)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(19)]* R(2.43467162e-2)); C[i + n * Int32(19)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(20)]* R(2.37635408e-2)); C[i + n * Int32(20)] = ctmp
        SUM = R(SUM + (ctmp))
        ctmp = R(Y[i + n * Int32(21)]* R(3.56972032e-2)); C[i + n * Int32(21)] = ctmp
        SUM = R(SUM + (ctmp))
        SUM = R(DIV(PRES, (SUM * (TEMP) * R(8.314510e7))))
        for k in 1:22
            C[i + n * Int32((k) - 1)] = MAX(C[i + n * Int32((k) - 1)], SMALL) * SUM
        end
    end
    return nothing
end

@inline function ratt2_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(3)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(4)])))
        RB[i + n * Int32(0)] = RF[i + n * Int32(0)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(2)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(4)])))
        RB[i + n * Int32(1)] = RF[i + n * Int32(1)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(4)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(5)])))
        RB[i + n * Int32(2)] = RF[i + n * Int32(2)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(4)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(5)])))
        RB[i + n * Int32(3)] = RF[i + n * Int32(3)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(1)]*PFAC), EG[i + n * Int32(0)]))
        RB[i + n * Int32(4)] = RF[i + n * Int32(4)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(1)]*PFAC), EG[i + n * Int32(0)]))
        RB[i + n * Int32(5)] = RF[i + n * Int32(5)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(1)]*PFAC), EG[i + n * Int32(0)]))
        RB[i + n * Int32(6)] = RF[i + n * Int32(6)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(1)]*PFAC), EG[i + n * Int32(0)]))
        RB[i + n * Int32(7)] = RF[i + n * Int32(7)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(4)]*PFAC), EG[i + n * Int32(5)]))
        RB[i + n * Int32(8)] = RF[i + n * Int32(8)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(2)]*PFAC), EG[i + n * Int32(4)]))
        RB[i + n * Int32(9)] = RF[i + n * Int32(9)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(2)]*PFAC), EG[i + n * Int32(3)]))
        RB[i + n * Int32(10)] = RF[i + n * Int32(10)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(3)]*PFAC), EG[i + n * Int32(6)]))
        RB[i + n * Int32(11)] = RF[i + n * Int32(11)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(3)]*PFAC), EG[i + n * Int32(6)]))
        RB[i + n * Int32(12)] = RF[i + n * Int32(12)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(3)]*PFAC), EG[i + n * Int32(6)]))
        RB[i + n * Int32(13)] = RF[i + n * Int32(13)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(3)]*PFAC), EG[i + n * Int32(6)]))
        RB[i + n * Int32(14)] = RF[i + n * Int32(14)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(4)]*PFAC), EG[i + n * Int32(7)]))
        RB[i + n * Int32(15)] = RF[i + n * Int32(15)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(5)])))
        RB[i + n * Int32(16)] = RF[i + n * Int32(16)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(3)])))
        RB[i + n * Int32(17)] = RF[i + n * Int32(17)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(4)])))
        RB[i + n * Int32(18)] = RF[i + n * Int32(18)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(4)])))
        RB[i + n * Int32(19)] = RF[i + n * Int32(19)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(5)])))
        RB[i + n * Int32(20)] = RF[i + n * Int32(20)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(7)])))
        RB[i + n * Int32(21)] = RF[i + n * Int32(21)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(6)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(7)])))
        RB[i + n * Int32(22)] = RF[i + n * Int32(22)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(7)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(6)])))
        RB[i + n * Int32(23)] = RF[i + n * Int32(23)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(7)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(5)])))
        RB[i + n * Int32(24)] = RF[i + n * Int32(24)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt3_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(7)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(6)])))
        RB[i + n * Int32(25)] = RF[i + n * Int32(25)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(7)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(6)])))
        RB[i + n * Int32(26)] = RF[i + n * Int32(26)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(7)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(6)])))
        RB[i + n * Int32(27)] = RF[i + n * Int32(27)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(13)]*PFAC), EG[i + n * Int32(14)]))
        RB[i + n * Int32(28)] = RF[i + n * Int32(28)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(13)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(29)] = RF[i + n * Int32(29)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(13)]*PFAC), EG[i + n * Int32(16)]))
        RB[i + n * Int32(30)] = RF[i + n * Int32(30)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(13)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(31)] = RF[i + n * Int32(31)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(13)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(32)] = RF[i + n * Int32(32)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(8)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(33)] = RF[i + n * Int32(33)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(8)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(34)] = RF[i + n * Int32(34)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(8)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(9)])))
        RB[i + n * Int32(35)] = RF[i + n * Int32(35)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(5)]*EG[i + n * Int32(8)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(36)] = RF[i + n * Int32(36)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(8)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(37)] = RF[i + n * Int32(37)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(13)]*PFAC), EG[i + n * Int32(24)]))
        RB[i + n * Int32(38)] = RF[i + n * Int32(38)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(14)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(39)] = RF[i + n * Int32(39)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(15)]*PFAC), EG[i + n * Int32(16)]))
        RB[i + n * Int32(40)] = RF[i + n * Int32(40)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(41)] = RF[i + n * Int32(41)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(42)] = RF[i + n * Int32(42)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(43)] = RF[i + n * Int32(43)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(44)] = RF[i + n * Int32(44)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*PFAC), (EG[i + n * Int32(1)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(45)] = RF[i + n * Int32(45)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(46)] = RF[i + n * Int32(46)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(9)]*PFAC), EG[i + n * Int32(11)]))
        RB[i + n * Int32(47)] = RF[i + n * Int32(47)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(48)] = RF[i + n * Int32(48)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(49)] = RF[i + n * Int32(49)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt4_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(50)] = RF[i + n * Int32(50)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(1)]*EG[i + n * Int32(14)]*PFAC)))
        RB[i + n * Int32(51)] = RF[i + n * Int32(51)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(52)] = RF[i + n * Int32(52)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(8)])))
        RB[i + n * Int32(53)] = RF[i + n * Int32(53)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(54)] = RF[i + n * Int32(54)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(13)]*PFAC), EG[i + n * Int32(25)]))
        RB[i + n * Int32(55)] = RF[i + n * Int32(55)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(56)] = RF[i + n * Int32(56)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(9)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(57)] = RF[i + n * Int32(57)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(10)], EG[i + n * Int32(9)]))
        RB[i + n * Int32(58)] = RF[i + n * Int32(58)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(8)])))
        RB[i + n * Int32(59)] = RF[i + n * Int32(59)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(60)] = RF[i + n * Int32(60)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(61)] = RF[i + n * Int32(61)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(62)] = RF[i + n * Int32(62)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(0)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(63)] = RF[i + n * Int32(63)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(4)]*EG[i + n * Int32(13)]*PFAC)))
        RB[i + n * Int32(64)] = RF[i + n * Int32(64)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(10)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(65)] = RF[i + n * Int32(65)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(10)], EG[i + n * Int32(9)]))
        RB[i + n * Int32(66)] = RF[i + n * Int32(66)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(10)], EG[i + n * Int32(9)]))
        RB[i + n * Int32(67)] = RF[i + n * Int32(67)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(10)], EG[i + n * Int32(9)]))
        RB[i + n * Int32(68)] = RF[i + n * Int32(68)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(14)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(69)] = RF[i + n * Int32(69)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(16)]*PFAC), EG[i + n * Int32(17)]))
        RB[i + n * Int32(70)] = RF[i + n * Int32(70)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(71)] = RF[i + n * Int32(71)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(72)] = RF[i + n * Int32(72)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(73)] = RF[i + n * Int32(73)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(74)] = RF[i + n * Int32(74)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt5_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(7)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(75)] = RF[i + n * Int32(75)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(76)] = RF[i + n * Int32(76)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(11)]*PFAC), EG[i + n * Int32(12)]))
        RB[i + n * Int32(77)] = RF[i + n * Int32(77)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(78)] = RF[i + n * Int32(78)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(9)])))
        RB[i + n * Int32(79)] = RF[i + n * Int32(79)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(10)])))
        RB[i + n * Int32(80)] = RF[i + n * Int32(80)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(17)])))
        RB[i + n * Int32(81)] = RF[i + n * Int32(81)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(82)] = RF[i + n * Int32(82)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(12)])))
        RB[i + n * Int32(83)] = RF[i + n * Int32(83)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(17)])))
        RB[i + n * Int32(84)] = RF[i + n * Int32(84)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(7)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(12)])))
        RB[i + n * Int32(85)] = RF[i + n * Int32(85)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(86)] = RF[i + n * Int32(86)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(15)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(87)] = RF[i + n * Int32(87)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(15)]*PFAC), EG[i + n * Int32(27)]))
        RB[i + n * Int32(88)] = RF[i + n * Int32(88)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(16)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(89)] = RF[i + n * Int32(89)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(90)] = RF[i + n * Int32(90)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(91)] = RF[i + n * Int32(91)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(11)]*PFAC), EG[i + n * Int32(23)]))
        RB[i + n * Int32(92)] = RF[i + n * Int32(92)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(11)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(93)] = RF[i + n * Int32(93)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(94)] = RF[i + n * Int32(94)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(95)] = RF[i + n * Int32(95)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(96)] = RF[i + n * Int32(96)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(10)])))
        RB[i + n * Int32(97)] = RF[i + n * Int32(97)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(98)] = RF[i + n * Int32(98)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(99)] = RF[i + n * Int32(99)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt6_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(17)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(100)] = RF[i + n * Int32(100)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(101)] = RF[i + n * Int32(101)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(102)] = RF[i + n * Int32(102)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(103)] = RF[i + n * Int32(103)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(104)] = RF[i + n * Int32(104)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(105)] = RF[i + n * Int32(105)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(12)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(11)])))
        RB[i + n * Int32(106)] = RF[i + n * Int32(106)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(10)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(107)] = RF[i + n * Int32(107)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(13)]*EG[i + n * Int32(13)]*PFAC)))
        RB[i + n * Int32(108)] = RF[i + n * Int32(108)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(13)]*EG[i + n * Int32(13)]*PFAC)))
        RB[i + n * Int32(109)] = RF[i + n * Int32(109)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(8)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(110)] = RF[i + n * Int32(110)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(111)] = RF[i + n * Int32(111)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(24)]*EG[i + n * Int32(24)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(13)]*EG[i + n * Int32(18)]*PFAC)))
        RB[i + n * Int32(112)] = RF[i + n * Int32(112)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(18)], EG[i + n * Int32(19)]))
        RB[i + n * Int32(113)] = RF[i + n * Int32(113)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(20)], (EG[i + n * Int32(1)]*EG[i + n * Int32(18)]*PFAC)))
        RB[i + n * Int32(114)] = RF[i + n * Int32(114)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(18)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(24)])))
        RB[i + n * Int32(115)] = RF[i + n * Int32(115)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(18)]), (EG[i + n * Int32(9)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(116)] = RF[i + n * Int32(116)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(18)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(117)] = RF[i + n * Int32(117)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(18)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(118)] = RF[i + n * Int32(118)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*EG[i + n * Int32(18)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(119)] = RF[i + n * Int32(119)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(18)]*PFAC), EG[i + n * Int32(28)]))
        RB[i + n * Int32(120)] = RF[i + n * Int32(120)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(18)], EG[i + n * Int32(19)]))
        RB[i + n * Int32(121)] = RF[i + n * Int32(121)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(19)]), (EG[i + n * Int32(9)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(122)] = RF[i + n * Int32(122)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(19)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(123)] = RF[i + n * Int32(123)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(19)]), (EG[i + n * Int32(9)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(124)] = RF[i + n * Int32(124)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt7_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(25)]*PFAC), EG[i + n * Int32(26)]))
        RB[i + n * Int32(125)] = RF[i + n * Int32(125)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(25)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(24)])))
        RB[i + n * Int32(126)] = RF[i + n * Int32(126)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(25)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(127)] = RF[i + n * Int32(127)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(25)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(24)])))
        RB[i + n * Int32(128)] = RF[i + n * Int32(128)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(25)]), (EG[i + n * Int32(9)]*EG[i + n * Int32(14)])))
        RB[i + n * Int32(129)] = RF[i + n * Int32(129)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(25)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(24)])))
        RB[i + n * Int32(130)] = RF[i + n * Int32(130)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(20)]*PFAC), EG[i + n * Int32(21)]))
        RB[i + n * Int32(131)] = RF[i + n * Int32(131)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(132)] = RF[i + n * Int32(132)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(19)])))
        RB[i + n * Int32(133)] = RF[i + n * Int32(133)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(134)] = RF[i + n * Int32(134)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(13)])))
        RB[i + n * Int32(135)] = RF[i + n * Int32(135)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(136)] = RF[i + n * Int32(136)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(137)] = RF[i + n * Int32(137)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(2)]*EG[i + n * Int32(26)])))
        RB[i + n * Int32(138)] = RF[i + n * Int32(138)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(15)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(139)] = RF[i + n * Int32(139)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(26)])))
        RB[i + n * Int32(140)] = RF[i + n * Int32(140)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(7)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(141)] = RF[i + n * Int32(141)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(142)] = RF[i + n * Int32(142)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(18)])))
        RB[i + n * Int32(143)] = RF[i + n * Int32(143)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(20)]*PFAC), EG[i + n * Int32(29)]))
        RB[i + n * Int32(144)] = RF[i + n * Int32(144)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(20)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(145)] = RF[i + n * Int32(145)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(26)], (EG[i + n * Int32(11)]*EG[i + n * Int32(13)]*PFAC)))
        RB[i + n * Int32(146)] = RF[i + n * Int32(146)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(26)]*PFAC), EG[i + n * Int32(27)]))
        RB[i + n * Int32(147)] = RF[i + n * Int32(147)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(148)] = RF[i + n * Int32(148)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(149)] = RF[i + n * Int32(149)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt8_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(150)] = RF[i + n * Int32(150)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(151)] = RF[i + n * Int32(151)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(25)])))
        RB[i + n * Int32(152)] = RF[i + n * Int32(152)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(26)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(13)]*EG[i + n * Int32(16)]*PFAC)))
        RB[i + n * Int32(153)] = RF[i + n * Int32(153)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV(EG[i + n * Int32(21)], (EG[i + n * Int32(0)]*EG[i + n * Int32(19)]*PFAC)))
        RB[i + n * Int32(154)] = RF[i + n * Int32(154)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(21)]*PFAC), EG[i + n * Int32(22)]))
        RB[i + n * Int32(155)] = RF[i + n * Int32(155)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(156)] = RF[i + n * Int32(156)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(157)] = RF[i + n * Int32(157)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(15)])))
        RB[i + n * Int32(158)] = RF[i + n * Int32(158)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(9)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(159)] = RF[i + n * Int32(159)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(160)] = RF[i + n * Int32(160)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(161)] = RF[i + n * Int32(161)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(27)])))
        RB[i + n * Int32(162)] = RF[i + n * Int32(162)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(163)] = RF[i + n * Int32(163)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(9)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(164)] = RF[i + n * Int32(164)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(19)])))
        RB[i + n * Int32(165)] = RF[i + n * Int32(165)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(166)] = RF[i + n * Int32(166)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(21)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(20)])))
        RB[i + n * Int32(167)] = RF[i + n * Int32(167)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(21)]*PFAC), EG[i + n * Int32(30)]))
        RB[i + n * Int32(168)] = RF[i + n * Int32(168)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(22)]*PFAC), EG[i + n * Int32(23)]))
        RB[i + n * Int32(169)] = RF[i + n * Int32(169)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(170)] = RF[i + n * Int32(170)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(16)])))
        RB[i + n * Int32(171)] = RF[i + n * Int32(171)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(27)])))
        RB[i + n * Int32(172)] = RF[i + n * Int32(172)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(173)] = RF[i + n * Int32(173)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(23)])))
        RB[i + n * Int32(174)] = RF[i + n * Int32(174)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt9_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        SMALL_INV = R(R(1e37))
        RU = R(R(8.31451e7))
        PATM = R(R(1.01325e6))
        PFAC = R(DIV(PATM, (RU*(TEMP))))
        # real rtemp_inv
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(7)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(175)] = RF[i + n * Int32(175)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(11)]*EG[i + n * Int32(16)]*PFAC)))
        RB[i + n * Int32(176)] = RF[i + n * Int32(176)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(7)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(23)])))
        RB[i + n * Int32(177)] = RF[i + n * Int32(177)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(23)])))
        RB[i + n * Int32(178)] = RF[i + n * Int32(178)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(23)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(179)] = RF[i + n * Int32(179)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(23)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(180)] = RF[i + n * Int32(180)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(23)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(181)] = RF[i + n * Int32(181)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(10)]*EG[i + n * Int32(23)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(182)] = RF[i + n * Int32(182)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(23)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(183)] = RF[i + n * Int32(183)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(28)]*PFAC), EG[i + n * Int32(29)]))
        RB[i + n * Int32(184)] = RF[i + n * Int32(184)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(28)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(19)])))
        RB[i + n * Int32(185)] = RF[i + n * Int32(185)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(28)]), (EG[i + n * Int32(3)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(186)] = RF[i + n * Int32(186)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(28)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(16)]*EG[i + n * Int32(20)]*PFAC)))
        RB[i + n * Int32(187)] = RF[i + n * Int32(187)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(15)]*EG[i + n * Int32(28)]), (EG[i + n * Int32(13)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(188)] = RF[i + n * Int32(188)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(29)]*PFAC), EG[i + n * Int32(30)]))
        RB[i + n * Int32(189)] = RF[i + n * Int32(189)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(21)])))
        RB[i + n * Int32(190)] = RF[i + n * Int32(190)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(191)] = RF[i + n * Int32(191)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(1)]*EG[i + n * Int32(11)]*EG[i + n * Int32(25)]*PFAC)))
        RB[i + n * Int32(192)] = RF[i + n * Int32(192)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(15)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(193)] = RF[i + n * Int32(193)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(194)] = RF[i + n * Int32(194)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(195)] = RF[i + n * Int32(195)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(7)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(196)] = RF[i + n * Int32(196)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(29)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(197)] = RF[i + n * Int32(197)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(198)] = RF[i + n * Int32(198)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(1)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(0)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(199)] = RF[i + n * Int32(199)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(2)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(16)]*EG[i + n * Int32(22)])))
        RB[i + n * Int32(200)] = RF[i + n * Int32(200)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(4)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(5)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(201)] = RF[i + n * Int32(201)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(3)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(6)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(202)] = RF[i + n * Int32(202)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(6)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(4)]*EG[i + n * Int32(16)]*EG[i + n * Int32(22)]*PFAC)))
        RB[i + n * Int32(203)] = RF[i + n * Int32(203)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(11)]*EG[i + n * Int32(30)]), (EG[i + n * Int32(12)]*EG[i + n * Int32(29)])))
        RB[i + n * Int32(204)] = RF[i + n * Int32(204)] * MIN(rtemp_inv, SMALL_INV)
        rtemp_inv = R(DIV((EG[i + n * Int32(20)]*EG[i + n * Int32(22)]), (EG[i + n * Int32(11)]*EG[i + n * Int32(28)])))
        RB[i + n * Int32(205)] = RF[i + n * Int32(205)] * MIN(rtemp_inv, SMALL_INV)
    end
    return nothing
end

@inline function ratt10_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        ALOGT = R(LOG(TEMP))
        RKLOW[i + n * Int32(0)] = EXP(R(4.22794408e1) -R(9.e-1)*ALOGT + DIV(R(8.55468335e2),TEMP))
        RKLOW[i + n * Int32(1)] = EXP(R(6.37931383e1) -R(3.42e0)*ALOGT - DIV(R(4.24463259e4),TEMP))
        RKLOW[i + n * Int32(2)] = EXP(R(6.54619238e1) -R(3.74e0)*ALOGT - DIV(R(9.74227469e2),TEMP))
        RKLOW[i + n * Int32(3)] = EXP(R(5.55621468e1) -R(2.57e0)*ALOGT - DIV(R(7.17083751e2),TEMP))
        RKLOW[i + n * Int32(4)] = EXP(R(6.33329483e1) -R(3.14e0)*ALOGT - DIV(R(6.18956501e2),TEMP))
        RKLOW[i + n * Int32(5)] = EXP(R(7.69748493e1) -R(5.11e0)*ALOGT - DIV(R(3.57032226e3),TEMP))
        RKLOW[i + n * Int32(6)] = EXP(R(6.98660102e1) -R(4.8e0)*ALOGT - DIV(R(2.79788467e3),TEMP))
        RKLOW[i + n * Int32(7)] = EXP(R(7.68923562e1) -R(4.76e0)*ALOGT - DIV(R(1.22784867e3),TEMP))
        RKLOW[i + n * Int32(8)] = EXP(R(1.11312542e2) -R(9.588e0)*ALOGT - DIV(R(2.566405e3),TEMP))
        RKLOW[i + n * Int32(9)] = EXP(R(1.15700234e2) -R(9.67e0)*ALOGT - DIV(R(3.13000767e3),TEMP))
        RKLOW[i + n * Int32(10)] = EXP(R(3.54348644e1) -R(6.4e-1)*ALOGT - DIV(R(2.50098684e4),TEMP))
        RKLOW[i + n * Int32(11)] = EXP(R(6.3111756e1) -R(3.4e0)*ALOGT - DIV(R(1.80145126e4),TEMP))
        RKLOW[i + n * Int32(12)] = EXP(R(9.57409899e1) -R(7.64e0)*ALOGT - DIV(R(5.98827834e3),TEMP))
        RKLOW[i + n * Int32(13)] = EXP(R(6.9414025e1) -R(3.86e0)*ALOGT - DIV(R(1.67067934e3),TEMP))
        RKLOW[i + n * Int32(14)] = EXP(R(1.35001549e2) -R(1.194e1)*ALOGT - DIV(R(4.9163262e3),TEMP))
        RKLOW[i + n * Int32(15)] = EXP(R(9.14494773e1) -R(7.297e0)*ALOGT - DIV(R(2.36511834e3),TEMP))
        RKLOW[i + n * Int32(16)] = EXP(R(1.17075165e2) -R(9.31e0)*ALOGT - DIV(R(5.02512164e4),TEMP))
        RKLOW[i + n * Int32(17)] = EXP(R(9.68908955e1) -R(7.62e0)*ALOGT - DIV(R(3.50742017e3),TEMP))
        RKLOW[i + n * Int32(18)] = EXP(R(9.50941235e1) -R(7.08e0)*ALOGT - DIV(R(3.36400342e3),TEMP))
        RKLOW[i + n * Int32(19)] = EXP(R(1.38440285e2) -R(1.2e1)*ALOGT - DIV(R(3.00309643e3),TEMP))
        RKLOW[i + n * Int32(20)] = EXP(R(8.93324137e1) -R(6.66e0)*ALOGT - DIV(R(3.52251667e3),TEMP))
    end
    return nothing
end

@inline function ratx_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        CTOT = R(R(0.0))
        # real PR, PCOR, PRLOG, FCENT, FCLOG, XN
        # real CPRLOG, FLOG, FC
        # real SQR
        SMALL = R(R(floatmin(Float32)))
        for k in 1:22
            CTOT = R(CTOT + (C[i + n * Int32((k) - 1)]))
        end
        CTB_10 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_114 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(1.5e0)*C[i + n * Int32(13)] + R(1.5e0)*C[i + n * Int32(14)])
        CTB_16 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        PR = R(RKLOW[i + n * Int32(0)] * DIV(CTB_16, RF[i + n * Int32(15)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.654e-1)*EXP(DIV(-TEMP,R(9.4e1))) + R(7.346e-1)*EXP(DIV(-TEMP,R(1.756e3))) + EXP(DIV(R(-5.182e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(15)] = RF[i + n * Int32(15)] * PCOR
        RB[i + n * Int32(15)] = RB[i + n * Int32(15)] * PCOR
        PR = R(RKLOW[i + n * Int32(1)] * DIV(CTB_10, RF[i + n * Int32(30)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(6.8e-2)*EXP(DIV(-TEMP,R(1.97e2))) + R(9.32e-1)*EXP(DIV(-TEMP,R(1.54e3))) + EXP(DIV(R(-1.03e4),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(30)] = RF[i + n * Int32(30)] * PCOR
        RB[i + n * Int32(30)] = RB[i + n * Int32(30)] * PCOR
        PR = R(RKLOW[i + n * Int32(2)] * DIV(CTB_10, RF[i + n * Int32(38)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(4.243e-1)*EXP(DIV(-TEMP,R(2.37e2))) + R(5.757e-1)*EXP(DIV(-TEMP,R(1.652e3))) + EXP(DIV(R(-5.069e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(38)] = RF[i + n * Int32(38)] * PCOR
        RB[i + n * Int32(38)] = RB[i + n * Int32(38)] * PCOR
        PR = R(RKLOW[i + n * Int32(3)] * DIV(CTB_10, RF[i + n * Int32(40)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.176e-1)*EXP(DIV(-TEMP,R(2.71e2))) + R(7.824e-1)*EXP(DIV(-TEMP,R(2.755e3))) + EXP(DIV(R(-6.57e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(40)] = RF[i + n * Int32(40)] * PCOR
        RB[i + n * Int32(40)] = RB[i + n * Int32(40)] * PCOR
        PR = R(RKLOW[i + n * Int32(4)] * DIV(CTB_10, RF[i + n * Int32(47)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(3.2e-1)*EXP(DIV(-TEMP,R(7.8e1))) + R(6.8e-1)*EXP(DIV(-TEMP,R(1.995e3))) + EXP(DIV(R(-5.59e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(47)] = RF[i + n * Int32(47)] * PCOR
        RB[i + n * Int32(47)] = RB[i + n * Int32(47)] * PCOR
        PR = R(RKLOW[i + n * Int32(5)] * DIV(CTB_10, RF[i + n * Int32(55)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(4.093e-1)*EXP(DIV(-TEMP,R(2.75e2))) + R(5.907e-1)*EXP(DIV(-TEMP,R(1.226e3))) + EXP(DIV(R(-5.185e3), TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(55)] = RF[i + n * Int32(55)] * PCOR
        RB[i + n * Int32(55)] = RB[i + n * Int32(55)] * PCOR
        PR = R(RKLOW[i + n * Int32(6)] * DIV(CTB_10, RF[i + n * Int32(70)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.42e-1)*EXP(DIV(-TEMP,R(9.4e1))) + R(7.58e-1)*EXP(DIV(-TEMP,R(1.555e3))) + EXP(DIV(R(-4.2e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(70)] = RF[i + n * Int32(70)] * PCOR
        RB[i + n * Int32(70)] = RB[i + n * Int32(70)] * PCOR
        PR = R(RKLOW[i + n * Int32(7)] * DIV(CTB_10, RF[i + n * Int32(77)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.17e-1)*EXP(DIV(-TEMP,R(7.4e1))) + R(7.83e-1)*EXP(DIV(-TEMP,R(2.941e3))) + EXP(DIV(R(-6.964e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(77)] = RF[i + n * Int32(77)] * PCOR
        RB[i + n * Int32(77)] = RB[i + n * Int32(77)] * PCOR
        PR = R(RKLOW[i + n * Int32(8)] * DIV(CTB_10, RF[i + n * Int32(88)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(3.827e-1)*EXP(DIV(-TEMP,R(1.3076e1))) + R(6.173e-1)*EXP(DIV(-TEMP,R(2.078e3))) + EXP(DIV(R(-5.093e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(88)] = RF[i + n * Int32(88)] * PCOR
        RB[i + n * Int32(88)] = RB[i + n * Int32(88)] * PCOR
        PR = R(RKLOW[i + n * Int32(9)] * DIV(CTB_10, RF[i + n * Int32(92)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(4.675e-1)*EXP(DIV(-TEMP,R(1.51e2))) + R(5.325e-1)*EXP(DIV(-TEMP,R(1.038e3))) + EXP(DIV(R(-4.97e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(92)] = RF[i + n * Int32(92)] * PCOR
        RB[i + n * Int32(92)] = RB[i + n * Int32(92)] * PCOR
        PR = R(RKLOW[i + n * Int32(10)] * DIV(CTB_114, RF[i + n * Int32(113)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        RF[i + n * Int32(113)] = RF[i + n * Int32(113)] * PCOR
        RB[i + n * Int32(113)] = RB[i + n * Int32(113)] * PCOR
        PR = R(RKLOW[i + n * Int32(11)] * DIV(CTB_10, RF[i + n * Int32(114)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(-9.816e-1)*EXP(DIV(-TEMP,R(5.3837e3))) + R(1.9816e0)*EXP(DIV(-TEMP,R(4.2932e0))) + EXP(DIV(R(7.95e-2),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(114)] = RF[i + n * Int32(114)] * PCOR
        RB[i + n * Int32(114)] = RB[i + n * Int32(114)] * PCOR
    end
    return nothing
end

@inline function ratxb_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        TEMP = R(T[i]*tconv)
        CTOT = R(R(0.0))
        # real PR, PCOR, PRLOG, FCENT, FCLOG, XN
        # real CPRLOG, FLOG, FC, SQR
        SMALL = R(R(floatmin(Float32)))
        for k in 1:22
            CTOT = R(CTOT + (C[i + n * Int32((k) - 1)]))
        end
        CTB_5 = R(CTOT - C[i + n * Int32(0)] - C[i + n * Int32(5)] + C[i + n * Int32(9)] - C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_9 = R(CTOT - R(2.7e-1)*C[i + n * Int32(0)] + R(2.65e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_10 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_11 = R(CTOT + R(1.4e0)*C[i + n * Int32(0)] + R(1.44e1)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(7.5e-1)*C[i + n * Int32(10)] + R(2.6e0)*C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_12 = R(CTOT - C[i + n * Int32(3)] - C[i + n * Int32(5)] - R(2.5e-1)*C[i + n * Int32(10)] + R(5.e-1)*C[i + n * Int32(11)] + R(5.e-1)*C[i + n * Int32(15)] - C[i + n * Int32(21)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_29 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(3)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + R(2.5e0)*C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)] + R(2.e0)*C[i + n * Int32(13)] + R(2.e0)*C[i + n * Int32(14)])
        CTB_190 = R(CTOT + C[i + n * Int32(0)] + R(5.e0)*C[i + n * Int32(5)] + C[i + n * Int32(9)] + R(5.e-1)*C[i + n * Int32(10)] + C[i + n * Int32(11)] + R(2.e0)*C[i + n * Int32(15)])
        RF[i + n * Int32(4)] = RF[i + n * Int32(4)]*CTB_5*C[i + n * Int32(1)]*C[i + n * Int32(1)]
        RB[i + n * Int32(4)] = RB[i + n * Int32(4)]*CTB_5*C[i + n * Int32(0)]
        RF[i + n * Int32(8)] = RF[i + n * Int32(8)]*CTB_9*C[i + n * Int32(1)]*C[i + n * Int32(4)]
        RB[i + n * Int32(8)] = RB[i + n * Int32(8)]*CTB_9*C[i + n * Int32(5)]
        RF[i + n * Int32(9)] = RF[i + n * Int32(9)]*CTB_10*C[i + n * Int32(2)]*C[i + n * Int32(1)]
        RB[i + n * Int32(9)] = RB[i + n * Int32(9)]*CTB_10*C[i + n * Int32(4)]
        RF[i + n * Int32(10)] = RF[i + n * Int32(10)]*CTB_11*C[i + n * Int32(2)]*C[i + n * Int32(2)]
        RB[i + n * Int32(10)] = RB[i + n * Int32(10)]*CTB_11*C[i + n * Int32(3)]
        RF[i + n * Int32(11)] = RF[i + n * Int32(11)]*CTB_12*C[i + n * Int32(1)]*C[i + n * Int32(3)]
        RB[i + n * Int32(11)] = RB[i + n * Int32(11)]*CTB_12*C[i + n * Int32(6)]
        RF[i + n * Int32(28)] = RF[i + n * Int32(28)]*CTB_29*C[i + n * Int32(10)]*C[i + n * Int32(2)]
        RB[i + n * Int32(28)] = RB[i + n * Int32(28)]*CTB_29*C[i + n * Int32(11)]
        RF[i + n * Int32(45)] = RF[i + n * Int32(45)]*CTB_10
        RB[i + n * Int32(45)] = RB[i + n * Int32(45)]*CTB_10*C[i + n * Int32(10)]*C[i + n * Int32(1)]
        RF[i + n * Int32(120)] = RF[i + n * Int32(120)]*CTOT*C[i + n * Int32(13)]*C[i + n * Int32(8)]
        RB[i + n * Int32(120)] = RB[i + n * Int32(120)]*CTOT*C[i + n * Int32(19)]
        PR = R(RKLOW[i + n * Int32(12)] * DIV(CTB_10, RF[i + n * Int32(125)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(6.63e-1)*EXP(DIV(-TEMP,R(1.707e3))) + R(3.37e-1)*EXP(DIV(-TEMP,R(3.2e3))) + EXP(DIV(R(-4.131e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(125)] = RF[i + n * Int32(125)] * PCOR
        RB[i + n * Int32(125)] = RB[i + n * Int32(125)] * PCOR
        PR = R(RKLOW[i + n * Int32(13)] * DIV(CTB_10, RF[i + n * Int32(131)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.18e-1)*EXP(DIV(-TEMP,R(2.075e2))) + R(7.82e-1)*EXP(DIV(-TEMP,R(2.663e3))) + EXP(DIV(R(-6.095e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(131)] = RF[i + n * Int32(131)] * PCOR
        RB[i + n * Int32(131)] = RB[i + n * Int32(131)] * PCOR
        PR = R(RKLOW[i + n * Int32(14)] * DIV(CTB_10, RF[i + n * Int32(144)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(8.25e-1)*EXP(DIV(-TEMP,R(1.3406e3))) + R(1.75e-1)*EXP(DIV(-TEMP,R(6.e4))) + EXP(DIV(R(-1.01398e4),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(144)] = RF[i + n * Int32(144)] * PCOR
        RB[i + n * Int32(144)] = RB[i + n * Int32(144)] * PCOR
        PR = R(RKLOW[i + n * Int32(15)] * DIV(CTB_10, RF[i + n * Int32(147)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(4.5e-1)*EXP(DIV(-TEMP,R(8.9e3))) + R(5.5e-1)*EXP(DIV(-TEMP,R(4.35e3))) + EXP(DIV(R(-7.244e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(147)] = RF[i + n * Int32(147)] * PCOR
        RB[i + n * Int32(147)] = RB[i + n * Int32(147)] * PCOR
        PR = R(RKLOW[i + n * Int32(16)] * DIV(CTB_10, RF[i + n * Int32(154)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.655e-1)*EXP(DIV(-TEMP,R(1.8e2))) + R(7.345e-1)*EXP(DIV(-TEMP,R(1.035e3))) + EXP(DIV(R(-5.417e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(154)] = RF[i + n * Int32(154)] * PCOR
        RB[i + n * Int32(154)] = RB[i + n * Int32(154)] * PCOR
        PR = R(RKLOW[i + n * Int32(17)] * DIV(CTB_10, RF[i + n * Int32(155)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(2.47e-2)*EXP(DIV(-TEMP,R(2.1e2))) + R(9.753e-1)*EXP(DIV(-TEMP,R(9.84e2))) + EXP(DIV(R(-4.374e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(155)] = RF[i + n * Int32(155)] * PCOR
        RB[i + n * Int32(155)] = RB[i + n * Int32(155)] * PCOR
        PR = R(RKLOW[i + n * Int32(18)] * DIV(CTB_10, RF[i + n * Int32(169)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(1.578e-1)*EXP(DIV(-TEMP,R(1.25e2))) + R(8.422e-1)*EXP(DIV(-TEMP,R(2.219e3))) + EXP(DIV(R(-6.882e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(169)] = RF[i + n * Int32(169)] * PCOR
        RB[i + n * Int32(169)] = RB[i + n * Int32(169)] * PCOR
        PR = R(RKLOW[i + n * Int32(19)] * DIV(CTB_10, RF[i + n * Int32(184)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(9.8e-1)*EXP(DIV(-TEMP,R(1.0966e3))) + R(2.e-2)*EXP(DIV(-TEMP,R(1.0966e3))) + EXP(DIV(R(-6.8595e3),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(184)] = RF[i + n * Int32(184)] * PCOR
        RB[i + n * Int32(184)] = RB[i + n * Int32(184)] * PCOR
        PR = R(RKLOW[i + n * Int32(20)] * DIV(CTB_190, RF[i + n * Int32(189)]))
        PCOR = R(DIV(PR, (R(1.0) + PR)))
        PRLOG = R(LOG10(MAX(PR,SMALL)))
        FCENT = R(R(0.e0)*EXP(DIV(-TEMP,R(1.e3))) + R(1.e0)*EXP(DIV(-TEMP,R(1.31e3))) + EXP(DIV(R(-4.8097e4),TEMP)))
        FCLOG = R(LOG10(MAX(FCENT,SMALL)))
        XN = R(R(0.75) - R(1.27)*FCLOG)
        CPRLOG = R(PRLOG - (R(0.4) + R(0.67)*FCLOG))
        SQR = R(DIV(CPRLOG, (XN-R(0.14)*CPRLOG)))
        FLOG = R(DIV(FCLOG, (R(1.0) + SQR*SQR)))
        FC = R(EXP10(FLOG))
        PCOR = R(FC * PCOR)
        RF[i + n * Int32(189)] = RF[i + n * Int32(189)] * PCOR
        RB[i + n * Int32(189)] = RB[i + n * Int32(189)] * PCOR
    end
    return nothing
end

@inline function ratx2_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        RF[i + n * Int32(0)] = RF[i + n * Int32(0)]*C[i + n * Int32(1)]*C[i + n * Int32(3)]
        RF[i + n * Int32(1)] = RF[i + n * Int32(1)]*C[i + n * Int32(2)]*C[i + n * Int32(0)]
        RF[i + n * Int32(2)] = RF[i + n * Int32(2)]*C[i + n * Int32(4)]*C[i + n * Int32(0)]
        RF[i + n * Int32(3)] = RF[i + n * Int32(3)]*C[i + n * Int32(4)]*C[i + n * Int32(4)]
        RF[i + n * Int32(5)] = RF[i + n * Int32(5)]*C[i + n * Int32(1)]*C[i + n * Int32(1)]*C[i + n * Int32(0)]
        RF[i + n * Int32(6)] = RF[i + n * Int32(6)]*C[i + n * Int32(1)]*C[i + n * Int32(1)]*C[i + n * Int32(5)]
        RF[i + n * Int32(7)] = RF[i + n * Int32(7)]*C[i + n * Int32(1)]*C[i + n * Int32(1)]*C[i + n * Int32(11)]
        RF[i + n * Int32(12)] = RF[i + n * Int32(12)]*C[i + n * Int32(1)]*C[i + n * Int32(3)]*C[i + n * Int32(3)]
        RF[i + n * Int32(13)] = RF[i + n * Int32(13)]*C[i + n * Int32(1)]*C[i + n * Int32(3)]*C[i + n * Int32(5)]
        RF[i + n * Int32(14)] = RF[i + n * Int32(14)]*C[i + n * Int32(1)]*C[i + n * Int32(3)]*C[i + n * Int32(21)]
        RF[i + n * Int32(15)] = RF[i + n * Int32(15)]*C[i + n * Int32(4)]*C[i + n * Int32(4)]
        RF[i + n * Int32(16)] = RF[i + n * Int32(16)]*C[i + n * Int32(6)]*C[i + n * Int32(1)]
        RF[i + n * Int32(17)] = RF[i + n * Int32(17)]*C[i + n * Int32(6)]*C[i + n * Int32(1)]
        RF[i + n * Int32(18)] = RF[i + n * Int32(18)]*C[i + n * Int32(6)]*C[i + n * Int32(1)]
        RF[i + n * Int32(19)] = RF[i + n * Int32(19)]*C[i + n * Int32(6)]*C[i + n * Int32(2)]
        RF[i + n * Int32(20)] = RF[i + n * Int32(20)]*C[i + n * Int32(6)]*C[i + n * Int32(4)]
        RF[i + n * Int32(21)] = RF[i + n * Int32(21)]*C[i + n * Int32(6)]*C[i + n * Int32(6)]
        RF[i + n * Int32(22)] = RF[i + n * Int32(22)]*C[i + n * Int32(6)]*C[i + n * Int32(6)]
        RF[i + n * Int32(23)] = RF[i + n * Int32(23)]*C[i + n * Int32(7)]*C[i + n * Int32(1)]
        RF[i + n * Int32(24)] = RF[i + n * Int32(24)]*C[i + n * Int32(7)]*C[i + n * Int32(1)]
        RF[i + n * Int32(25)] = RF[i + n * Int32(25)]*C[i + n * Int32(7)]*C[i + n * Int32(2)]
        RF[i + n * Int32(26)] = RF[i + n * Int32(26)]*C[i + n * Int32(7)]*C[i + n * Int32(4)]
        RF[i + n * Int32(27)] = RF[i + n * Int32(27)]*C[i + n * Int32(7)]*C[i + n * Int32(4)]
        RF[i + n * Int32(29)] = RF[i + n * Int32(29)]*C[i + n * Int32(10)]*C[i + n * Int32(4)]
        RF[i + n * Int32(30)] = RF[i + n * Int32(30)]*C[i + n * Int32(10)]*C[i + n * Int32(0)]
        RF[i + n * Int32(31)] = RF[i + n * Int32(31)]*C[i + n * Int32(10)]*C[i + n * Int32(3)]
        RF[i + n * Int32(32)] = RF[i + n * Int32(32)]*C[i + n * Int32(10)]*C[i + n * Int32(6)]
        RF[i + n * Int32(33)] = RF[i + n * Int32(33)]*C[i + n * Int32(2)]
        RF[i + n * Int32(34)] = RF[i + n * Int32(34)]*C[i + n * Int32(4)]
        RF[i + n * Int32(35)] = RF[i + n * Int32(35)]*C[i + n * Int32(0)]
        RF[i + n * Int32(36)] = RF[i + n * Int32(36)]*C[i + n * Int32(5)]
        RF[i + n * Int32(37)] = RF[i + n * Int32(37)]*C[i + n * Int32(3)]
        RF[i + n * Int32(38)] = RF[i + n * Int32(38)]*C[i + n * Int32(10)]
        RF[i + n * Int32(39)] = RF[i + n * Int32(39)]*C[i + n * Int32(11)]
        RF[i + n * Int32(40)] = RF[i + n * Int32(40)]*C[i + n * Int32(1)]
        RF[i + n * Int32(41)] = RF[i + n * Int32(41)]*C[i + n * Int32(1)]
        RF[i + n * Int32(42)] = RF[i + n * Int32(42)]*C[i + n * Int32(2)]
        RF[i + n * Int32(43)] = RF[i + n * Int32(43)]*C[i + n * Int32(2)]
        RF[i + n * Int32(44)] = RF[i + n * Int32(44)]*C[i + n * Int32(4)]
        RF[i + n * Int32(46)] = RF[i + n * Int32(46)]*C[i + n * Int32(3)]
        RF[i + n * Int32(47)] = RF[i + n * Int32(47)]*C[i + n * Int32(1)]
        RF[i + n * Int32(48)] = RF[i + n * Int32(48)]*C[i + n * Int32(0)]
        RF[i + n * Int32(49)] = RF[i + n * Int32(49)]*C[i + n * Int32(2)]
        RF[i + n * Int32(50)] = RF[i + n * Int32(50)]*C[i + n * Int32(3)]
        RF[i + n * Int32(51)] = RF[i + n * Int32(51)]*C[i + n * Int32(3)]
        RF[i + n * Int32(52)] = RF[i + n * Int32(52)]*C[i + n * Int32(4)]
        RF[i + n * Int32(53)] = RF[i + n * Int32(53)]*C[i + n * Int32(4)]
        RF[i + n * Int32(54)] = RF[i + n * Int32(54)]*C[i + n * Int32(6)]
        RF[i + n * Int32(55)] = RF[i + n * Int32(55)]*C[i + n * Int32(10)]
        RF[i + n * Int32(58)] = RF[i + n * Int32(58)]*C[i + n * Int32(21)]
        RF[i + n * Int32(59)] = RF[i + n * Int32(59)]*C[i + n * Int32(1)]
        RF[i + n * Int32(60)] = RF[i + n * Int32(60)]*C[i + n * Int32(2)]
        RF[i + n * Int32(61)] = RF[i + n * Int32(61)]*C[i + n * Int32(2)]
        RF[i + n * Int32(62)] = RF[i + n * Int32(62)]*C[i + n * Int32(4)]
        RF[i + n * Int32(63)] = RF[i + n * Int32(63)]*C[i + n * Int32(0)]
        RF[i + n * Int32(64)] = RF[i + n * Int32(64)]*C[i + n * Int32(3)]
        RF[i + n * Int32(65)] = RF[i + n * Int32(65)]*C[i + n * Int32(3)]
        RF[i + n * Int32(66)] = RF[i + n * Int32(66)]*C[i + n * Int32(5)]
        RF[i + n * Int32(67)] = RF[i + n * Int32(67)]*C[i + n * Int32(10)]
        RF[i + n * Int32(68)] = RF[i + n * Int32(68)]*C[i + n * Int32(11)]
        RF[i + n * Int32(69)] = RF[i + n * Int32(69)]*C[i + n * Int32(11)]
        RF[i + n * Int32(70)] = RF[i + n * Int32(70)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RF[i + n * Int32(71)] = RF[i + n * Int32(71)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RF[i + n * Int32(72)] = RF[i + n * Int32(72)]*C[i + n * Int32(12)]*C[i + n * Int32(2)]
        RF[i + n * Int32(73)] = RF[i + n * Int32(73)]*C[i + n * Int32(12)]*C[i + n * Int32(4)]
        RF[i + n * Int32(74)] = RF[i + n * Int32(74)]*C[i + n * Int32(12)]*C[i + n * Int32(3)]
        RF[i + n * Int32(75)] = RF[i + n * Int32(75)]*C[i + n * Int32(12)]*C[i + n * Int32(6)]
        RF[i + n * Int32(76)] = RF[i + n * Int32(76)]*C[i + n * Int32(12)]
        RF[i + n * Int32(77)] = RF[i + n * Int32(77)]*C[i + n * Int32(8)]*C[i + n * Int32(1)]
        RF[i + n * Int32(78)] = RF[i + n * Int32(78)]*C[i + n * Int32(8)]*C[i + n * Int32(2)]
        RF[i + n * Int32(79)] = RF[i + n * Int32(79)]*C[i + n * Int32(8)]*C[i + n * Int32(4)]
        RF[i + n * Int32(80)] = RF[i + n * Int32(80)]*C[i + n * Int32(8)]*C[i + n * Int32(4)]
        RF[i + n * Int32(81)] = RF[i + n * Int32(81)]*C[i + n * Int32(8)]*C[i + n * Int32(3)]
        RF[i + n * Int32(82)] = RF[i + n * Int32(82)]*C[i + n * Int32(8)]*C[i + n * Int32(3)]
        RF[i + n * Int32(83)] = RF[i + n * Int32(83)]*C[i + n * Int32(8)]*C[i + n * Int32(6)]
        RF[i + n * Int32(84)] = RF[i + n * Int32(84)]*C[i + n * Int32(8)]*C[i + n * Int32(6)]
        RF[i + n * Int32(85)] = RF[i + n * Int32(85)]*C[i + n * Int32(8)]*C[i + n * Int32(7)]
        RF[i + n * Int32(86)] = RF[i + n * Int32(86)]*C[i + n * Int32(8)]
        RF[i + n * Int32(87)] = RF[i + n * Int32(87)]*C[i + n * Int32(8)]
        RF[i + n * Int32(88)] = RF[i + n * Int32(88)]*C[i + n * Int32(8)]
        RF[i + n * Int32(89)] = RF[i + n * Int32(89)]*C[i + n * Int32(8)]*C[i + n * Int32(12)]
        RF[i + n * Int32(90)] = RF[i + n * Int32(90)]*C[i + n * Int32(8)]
        RF[i + n * Int32(91)] = RF[i + n * Int32(91)]*C[i + n * Int32(8)]
        RF[i + n * Int32(92)] = RF[i + n * Int32(92)]*C[i + n * Int32(8)]*C[i + n * Int32(8)]
        RF[i + n * Int32(93)] = RF[i + n * Int32(93)]*C[i + n * Int32(8)]*C[i + n * Int32(8)]
        RF[i + n * Int32(94)] = RF[i + n * Int32(94)]*C[i + n * Int32(8)]*C[i + n * Int32(16)]
        RF[i + n * Int32(95)] = RF[i + n * Int32(95)]*C[i + n * Int32(1)]
        RF[i + n * Int32(96)] = RF[i + n * Int32(96)]*C[i + n * Int32(1)]
        RF[i + n * Int32(97)] = RF[i + n * Int32(97)]*C[i + n * Int32(1)]
        RF[i + n * Int32(98)] = RF[i + n * Int32(98)]*C[i + n * Int32(2)]
        RF[i + n * Int32(99)] = RF[i + n * Int32(99)]*C[i + n * Int32(4)]
        RF[i + n * Int32(100)] = RF[i + n * Int32(100)]*C[i + n * Int32(3)]
        RF[i + n * Int32(101)] = RF[i + n * Int32(101)]*C[i + n * Int32(9)]*C[i + n * Int32(1)]
        RF[i + n * Int32(102)] = RF[i + n * Int32(102)]*C[i + n * Int32(9)]*C[i + n * Int32(2)]
        RF[i + n * Int32(103)] = RF[i + n * Int32(103)]*C[i + n * Int32(9)]*C[i + n * Int32(4)]
        RF[i + n * Int32(104)] = RF[i + n * Int32(104)]*C[i + n * Int32(9)]
        RF[i + n * Int32(105)] = RF[i + n * Int32(105)]*C[i + n * Int32(9)]
        RF[i + n * Int32(106)] = RF[i + n * Int32(106)]*C[i + n * Int32(9)]
        RF[i + n * Int32(107)] = RF[i + n * Int32(107)]*C[i + n * Int32(16)]*C[i + n * Int32(1)]
        RF[i + n * Int32(108)] = RF[i + n * Int32(108)]*C[i + n * Int32(16)]*C[i + n * Int32(2)]
        RF[i + n * Int32(109)] = RF[i + n * Int32(109)]*C[i + n * Int32(16)]*C[i + n * Int32(3)]
        RF[i + n * Int32(110)] = RF[i + n * Int32(110)]*C[i + n * Int32(16)]
        RF[i + n * Int32(111)] = RF[i + n * Int32(111)]*C[i + n * Int32(16)]
        RF[i + n * Int32(112)] = RF[i + n * Int32(112)]*C[i + n * Int32(16)]*C[i + n * Int32(16)]
        RF[i + n * Int32(113)] = RF[i + n * Int32(113)]*C[i + n * Int32(13)]
        RF[i + n * Int32(115)] = RF[i + n * Int32(115)]*C[i + n * Int32(13)]*C[i + n * Int32(2)]
        RF[i + n * Int32(116)] = RF[i + n * Int32(116)]*C[i + n * Int32(13)]*C[i + n * Int32(2)]
        RF[i + n * Int32(117)] = RF[i + n * Int32(117)]*C[i + n * Int32(13)]*C[i + n * Int32(4)]
        RF[i + n * Int32(118)] = RF[i + n * Int32(118)]*C[i + n * Int32(13)]*C[i + n * Int32(4)]
        RF[i + n * Int32(119)] = RF[i + n * Int32(119)]*C[i + n * Int32(13)]
        RF[i + n * Int32(121)] = RF[i + n * Int32(121)]*C[i + n * Int32(1)]
        RF[i + n * Int32(122)] = RF[i + n * Int32(122)]*C[i + n * Int32(2)]
        RF[i + n * Int32(123)] = RF[i + n * Int32(123)]*C[i + n * Int32(4)]
        RF[i + n * Int32(124)] = RF[i + n * Int32(124)]*C[i + n * Int32(3)]
        RF[i + n * Int32(125)] = RF[i + n * Int32(125)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RF[i + n * Int32(126)] = RF[i + n * Int32(126)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RF[i + n * Int32(127)] = RF[i + n * Int32(127)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RF[i + n * Int32(128)] = RF[i + n * Int32(128)]*C[i + n * Int32(17)]*C[i + n * Int32(2)]
        RF[i + n * Int32(129)] = RF[i + n * Int32(129)]*C[i + n * Int32(17)]*C[i + n * Int32(2)]
        RF[i + n * Int32(130)] = RF[i + n * Int32(130)]*C[i + n * Int32(17)]*C[i + n * Int32(4)]
        RF[i + n * Int32(131)] = RF[i + n * Int32(131)]*C[i + n * Int32(1)]
        RF[i + n * Int32(132)] = RF[i + n * Int32(132)]*C[i + n * Int32(1)]
        RF[i + n * Int32(133)] = RF[i + n * Int32(133)]*C[i + n * Int32(1)]
        RF[i + n * Int32(134)] = RF[i + n * Int32(134)]*C[i + n * Int32(2)]
        RF[i + n * Int32(135)] = RF[i + n * Int32(135)]*C[i + n * Int32(2)]
        RF[i + n * Int32(136)] = RF[i + n * Int32(136)]*C[i + n * Int32(4)]
        RF[i + n * Int32(137)] = RF[i + n * Int32(137)]*C[i + n * Int32(3)]
        RF[i + n * Int32(138)] = RF[i + n * Int32(138)]*C[i + n * Int32(3)]
        RF[i + n * Int32(139)] = RF[i + n * Int32(139)]*C[i + n * Int32(3)]
        RF[i + n * Int32(140)] = RF[i + n * Int32(140)]*C[i + n * Int32(6)]
        RF[i + n * Int32(141)] = RF[i + n * Int32(141)]*C[i + n * Int32(7)]
        RF[i + n * Int32(143)] = RF[i + n * Int32(143)]*C[i + n * Int32(8)]
        RF[i + n * Int32(144)] = RF[i + n * Int32(144)]*C[i + n * Int32(8)]
        RF[i + n * Int32(145)] = RF[i + n * Int32(145)]*C[i + n * Int32(8)]
        RF[i + n * Int32(147)] = RF[i + n * Int32(147)]*C[i + n * Int32(1)]
        RF[i + n * Int32(148)] = RF[i + n * Int32(148)]*C[i + n * Int32(1)]
        RF[i + n * Int32(149)] = RF[i + n * Int32(149)]*C[i + n * Int32(1)]
        RF[i + n * Int32(150)] = RF[i + n * Int32(150)]*C[i + n * Int32(2)]
        RF[i + n * Int32(151)] = RF[i + n * Int32(151)]*C[i + n * Int32(4)]
        RF[i + n * Int32(152)] = RF[i + n * Int32(152)]*C[i + n * Int32(3)]
        RF[i + n * Int32(153)] = RF[i + n * Int32(153)]*C[i + n * Int32(3)]
        RF[i + n * Int32(154)] = RF[i + n * Int32(154)]*C[i + n * Int32(14)]
        RF[i + n * Int32(155)] = RF[i + n * Int32(155)]*C[i + n * Int32(14)]*C[i + n * Int32(1)]
        RF[i + n * Int32(156)] = RF[i + n * Int32(156)]*C[i + n * Int32(14)]*C[i + n * Int32(1)]
        RF[i + n * Int32(157)] = RF[i + n * Int32(157)]*C[i + n * Int32(14)]*C[i + n * Int32(2)]
        RF[i + n * Int32(158)] = RF[i + n * Int32(158)]*C[i + n * Int32(14)]*C[i + n * Int32(2)]
        RF[i + n * Int32(159)] = RF[i + n * Int32(159)]*C[i + n * Int32(14)]*C[i + n * Int32(2)]
        RF[i + n * Int32(160)] = RF[i + n * Int32(160)]*C[i + n * Int32(14)]*C[i + n * Int32(4)]
        RF[i + n * Int32(161)] = RF[i + n * Int32(161)]*C[i + n * Int32(14)]*C[i + n * Int32(3)]
        RF[i + n * Int32(162)] = RF[i + n * Int32(162)]*C[i + n * Int32(14)]*C[i + n * Int32(6)]
        RF[i + n * Int32(163)] = RF[i + n * Int32(163)]*C[i + n * Int32(14)]
        RF[i + n * Int32(164)] = RF[i + n * Int32(164)]*C[i + n * Int32(14)]
        RF[i + n * Int32(165)] = RF[i + n * Int32(165)]*C[i + n * Int32(14)]
        RF[i + n * Int32(166)] = RF[i + n * Int32(166)]*C[i + n * Int32(14)]
        RF[i + n * Int32(167)] = RF[i + n * Int32(167)]*C[i + n * Int32(14)]*C[i + n * Int32(8)]
        RF[i + n * Int32(168)] = RF[i + n * Int32(168)]*C[i + n * Int32(14)]*C[i + n * Int32(8)]
        RF[i + n * Int32(169)] = RF[i + n * Int32(169)]*C[i + n * Int32(1)]
        RF[i + n * Int32(170)] = RF[i + n * Int32(170)]*C[i + n * Int32(1)]
        RF[i + n * Int32(171)] = RF[i + n * Int32(171)]*C[i + n * Int32(2)]
        RF[i + n * Int32(172)] = RF[i + n * Int32(172)]*C[i + n * Int32(2)]
        RF[i + n * Int32(173)] = RF[i + n * Int32(173)]*C[i + n * Int32(3)]
        RF[i + n * Int32(174)] = RF[i + n * Int32(174)]*C[i + n * Int32(6)]
        RF[i + n * Int32(175)] = RF[i + n * Int32(175)]*C[i + n * Int32(6)]
        RF[i + n * Int32(176)] = RF[i + n * Int32(176)]*C[i + n * Int32(6)]
        RF[i + n * Int32(177)] = RF[i + n * Int32(177)]*C[i + n * Int32(7)]
        RF[i + n * Int32(179)] = RF[i + n * Int32(179)]*C[i + n * Int32(15)]*C[i + n * Int32(1)]
        RF[i + n * Int32(180)] = RF[i + n * Int32(180)]*C[i + n * Int32(15)]*C[i + n * Int32(2)]
        RF[i + n * Int32(181)] = RF[i + n * Int32(181)]*C[i + n * Int32(15)]*C[i + n * Int32(4)]
        RF[i + n * Int32(182)] = RF[i + n * Int32(182)]*C[i + n * Int32(15)]
        RF[i + n * Int32(183)] = RF[i + n * Int32(183)]*C[i + n * Int32(15)]*C[i + n * Int32(8)]
        RF[i + n * Int32(184)] = RF[i + n * Int32(184)]*C[i + n * Int32(19)]*C[i + n * Int32(1)]
        RF[i + n * Int32(185)] = RF[i + n * Int32(185)]*C[i + n * Int32(19)]*C[i + n * Int32(1)]
        RF[i + n * Int32(186)] = RF[i + n * Int32(186)]*C[i + n * Int32(19)]*C[i + n * Int32(6)]
        RF[i + n * Int32(187)] = RF[i + n * Int32(187)]*C[i + n * Int32(19)]*C[i + n * Int32(6)]
        RF[i + n * Int32(188)] = RF[i + n * Int32(188)]*C[i + n * Int32(19)]
        RF[i + n * Int32(189)] = RF[i + n * Int32(189)]*C[i + n * Int32(20)]*C[i + n * Int32(1)]
        RF[i + n * Int32(190)] = RF[i + n * Int32(190)]*C[i + n * Int32(20)]*C[i + n * Int32(1)]
        RF[i + n * Int32(191)] = RF[i + n * Int32(191)]*C[i + n * Int32(20)]*C[i + n * Int32(1)]
        RF[i + n * Int32(192)] = RF[i + n * Int32(192)]*C[i + n * Int32(20)]*C[i + n * Int32(2)]
        RF[i + n * Int32(193)] = RF[i + n * Int32(193)]*C[i + n * Int32(20)]*C[i + n * Int32(2)]
        RF[i + n * Int32(194)] = RF[i + n * Int32(194)]*C[i + n * Int32(20)]*C[i + n * Int32(2)]
        RF[i + n * Int32(195)] = RF[i + n * Int32(195)]*C[i + n * Int32(20)]*C[i + n * Int32(4)]
        RF[i + n * Int32(196)] = RF[i + n * Int32(196)]*C[i + n * Int32(20)]*C[i + n * Int32(6)]
        RF[i + n * Int32(197)] = RF[i + n * Int32(197)]*C[i + n * Int32(20)]*C[i + n * Int32(8)]
        RF[i + n * Int32(198)] = RF[i + n * Int32(198)]*C[i + n * Int32(1)]
        RF[i + n * Int32(199)] = RF[i + n * Int32(199)]*C[i + n * Int32(1)]
        RF[i + n * Int32(200)] = RF[i + n * Int32(200)]*C[i + n * Int32(2)]
        RF[i + n * Int32(201)] = RF[i + n * Int32(201)]*C[i + n * Int32(4)]
        RF[i + n * Int32(202)] = RF[i + n * Int32(202)]*C[i + n * Int32(3)]
        RF[i + n * Int32(203)] = RF[i + n * Int32(203)]*C[i + n * Int32(6)]
        RF[i + n * Int32(204)] = RF[i + n * Int32(204)]*C[i + n * Int32(8)]
    end
    return nothing
end

@inline function ratx4_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        RB[i + n * Int32(0)] = RB[i + n * Int32(0)]*C[i + n * Int32(2)]*C[i + n * Int32(4)]
        RB[i + n * Int32(1)] = RB[i + n * Int32(1)]*C[i + n * Int32(1)]*C[i + n * Int32(4)]
        RB[i + n * Int32(2)] = RB[i + n * Int32(2)]*C[i + n * Int32(1)]*C[i + n * Int32(5)]
        RB[i + n * Int32(3)] = RB[i + n * Int32(3)]*C[i + n * Int32(2)]*C[i + n * Int32(5)]
        RB[i + n * Int32(5)] = RB[i + n * Int32(5)]*C[i + n * Int32(0)]*C[i + n * Int32(0)]
        RB[i + n * Int32(6)] = RB[i + n * Int32(6)]*C[i + n * Int32(0)]*C[i + n * Int32(5)]
        RB[i + n * Int32(7)] = RB[i + n * Int32(7)]*C[i + n * Int32(0)]*C[i + n * Int32(11)]
        RB[i + n * Int32(12)] = RB[i + n * Int32(12)]*C[i + n * Int32(6)]*C[i + n * Int32(3)]
        RB[i + n * Int32(13)] = RB[i + n * Int32(13)]*C[i + n * Int32(6)]*C[i + n * Int32(5)]
        RB[i + n * Int32(14)] = RB[i + n * Int32(14)]*C[i + n * Int32(6)]*C[i + n * Int32(21)]
        RB[i + n * Int32(15)] = RB[i + n * Int32(15)]*C[i + n * Int32(7)]
        RB[i + n * Int32(16)] = RB[i + n * Int32(16)]*C[i + n * Int32(2)]*C[i + n * Int32(5)]
        RB[i + n * Int32(17)] = RB[i + n * Int32(17)]*C[i + n * Int32(3)]*C[i + n * Int32(0)]
        RB[i + n * Int32(18)] = RB[i + n * Int32(18)]*C[i + n * Int32(4)]*C[i + n * Int32(4)]
        RB[i + n * Int32(19)] = RB[i + n * Int32(19)]*C[i + n * Int32(4)]*C[i + n * Int32(3)]
        RB[i + n * Int32(20)] = RB[i + n * Int32(20)]*C[i + n * Int32(3)]*C[i + n * Int32(5)]
        RB[i + n * Int32(21)] = RB[i + n * Int32(21)]*C[i + n * Int32(3)]*C[i + n * Int32(7)]
        RB[i + n * Int32(22)] = RB[i + n * Int32(22)]*C[i + n * Int32(3)]*C[i + n * Int32(7)]
        RB[i + n * Int32(23)] = RB[i + n * Int32(23)]*C[i + n * Int32(6)]*C[i + n * Int32(0)]
        RB[i + n * Int32(24)] = RB[i + n * Int32(24)]*C[i + n * Int32(4)]*C[i + n * Int32(5)]
        RB[i + n * Int32(25)] = RB[i + n * Int32(25)]*C[i + n * Int32(4)]*C[i + n * Int32(6)]
        RB[i + n * Int32(26)] = RB[i + n * Int32(26)]*C[i + n * Int32(6)]*C[i + n * Int32(5)]
        RB[i + n * Int32(27)] = RB[i + n * Int32(27)]*C[i + n * Int32(6)]*C[i + n * Int32(5)]
        RB[i + n * Int32(29)] = RB[i + n * Int32(29)]*C[i + n * Int32(11)]*C[i + n * Int32(1)]
        RB[i + n * Int32(30)] = RB[i + n * Int32(30)]*C[i + n * Int32(12)]
        RB[i + n * Int32(31)] = RB[i + n * Int32(31)]*C[i + n * Int32(11)]*C[i + n * Int32(2)]
        RB[i + n * Int32(32)] = RB[i + n * Int32(32)]*C[i + n * Int32(11)]*C[i + n * Int32(4)]
        RB[i + n * Int32(33)] = RB[i + n * Int32(33)]*C[i + n * Int32(10)]*C[i + n * Int32(1)]
        RB[i + n * Int32(34)] = RB[i + n * Int32(34)]*C[i + n * Int32(1)]
        RB[i + n * Int32(35)] = RB[i + n * Int32(35)]*C[i + n * Int32(1)]
        RB[i + n * Int32(36)] = RB[i + n * Int32(36)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RB[i + n * Int32(37)] = RB[i + n * Int32(37)]*C[i + n * Int32(2)]
        RB[i + n * Int32(38)] = RB[i + n * Int32(38)]*C[i + n * Int32(16)]
        RB[i + n * Int32(39)] = RB[i + n * Int32(39)]*C[i + n * Int32(10)]
        RB[i + n * Int32(40)] = RB[i + n * Int32(40)]*C[i + n * Int32(12)]
        RB[i + n * Int32(41)] = RB[i + n * Int32(41)]*C[i + n * Int32(10)]*C[i + n * Int32(0)]
        RB[i + n * Int32(42)] = RB[i + n * Int32(42)]*C[i + n * Int32(10)]*C[i + n * Int32(4)]
        RB[i + n * Int32(43)] = RB[i + n * Int32(43)]*C[i + n * Int32(11)]*C[i + n * Int32(1)]
        RB[i + n * Int32(44)] = RB[i + n * Int32(44)]*C[i + n * Int32(10)]*C[i + n * Int32(5)]
        RB[i + n * Int32(46)] = RB[i + n * Int32(46)]*C[i + n * Int32(10)]*C[i + n * Int32(6)]
        RB[i + n * Int32(47)] = RB[i + n * Int32(47)]*C[i + n * Int32(8)]
        RB[i + n * Int32(48)] = RB[i + n * Int32(48)]*C[i + n * Int32(1)]*C[i + n * Int32(8)]
        RB[i + n * Int32(49)] = RB[i + n * Int32(49)]*C[i + n * Int32(1)]
        RB[i + n * Int32(50)] = RB[i + n * Int32(50)]*C[i + n * Int32(4)]
        RB[i + n * Int32(51)] = RB[i + n * Int32(51)]*C[i + n * Int32(11)]*C[i + n * Int32(1)]*C[i + n * Int32(1)]
        RB[i + n * Int32(52)] = RB[i + n * Int32(52)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RB[i + n * Int32(53)] = RB[i + n * Int32(53)]*C[i + n * Int32(5)]
        RB[i + n * Int32(54)] = RB[i + n * Int32(54)]*C[i + n * Int32(12)]*C[i + n * Int32(4)]
        RB[i + n * Int32(55)] = RB[i + n * Int32(55)]*C[i + n * Int32(17)]
        RB[i + n * Int32(56)] = RB[i + n * Int32(56)]*C[i + n * Int32(13)]*C[i + n * Int32(1)]
        RB[i + n * Int32(57)] = RB[i + n * Int32(57)]*C[i + n * Int32(13)]*C[i + n * Int32(0)]
        RB[i + n * Int32(58)] = RB[i + n * Int32(58)]*C[i + n * Int32(21)]
        RB[i + n * Int32(59)] = RB[i + n * Int32(59)]*C[i + n * Int32(0)]
        RB[i + n * Int32(60)] = RB[i + n * Int32(60)]*C[i + n * Int32(10)]*C[i + n * Int32(0)]
        RB[i + n * Int32(61)] = RB[i + n * Int32(61)]*C[i + n * Int32(1)]
        RB[i + n * Int32(62)] = RB[i + n * Int32(62)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RB[i + n * Int32(63)] = RB[i + n * Int32(63)]*C[i + n * Int32(8)]*C[i + n * Int32(1)]
        RB[i + n * Int32(64)] = RB[i + n * Int32(64)]*C[i + n * Int32(1)]*C[i + n * Int32(4)]*C[i + n * Int32(10)]
        RB[i + n * Int32(65)] = RB[i + n * Int32(65)]*C[i + n * Int32(10)]*C[i + n * Int32(5)]
        RB[i + n * Int32(66)] = RB[i + n * Int32(66)]*C[i + n * Int32(5)]
        RB[i + n * Int32(67)] = RB[i + n * Int32(67)]*C[i + n * Int32(10)]
        RB[i + n * Int32(68)] = RB[i + n * Int32(68)]*C[i + n * Int32(11)]
        RB[i + n * Int32(69)] = RB[i + n * Int32(69)]*C[i + n * Int32(12)]*C[i + n * Int32(10)]
        RB[i + n * Int32(71)] = RB[i + n * Int32(71)]*C[i + n * Int32(0)]
        RB[i + n * Int32(72)] = RB[i + n * Int32(72)]*C[i + n * Int32(4)]
        RB[i + n * Int32(73)] = RB[i + n * Int32(73)]*C[i + n * Int32(5)]
        RB[i + n * Int32(74)] = RB[i + n * Int32(74)]*C[i + n * Int32(6)]
        RB[i + n * Int32(75)] = RB[i + n * Int32(75)]*C[i + n * Int32(7)]
        RB[i + n * Int32(76)] = RB[i + n * Int32(76)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RB[i + n * Int32(77)] = RB[i + n * Int32(77)]*C[i + n * Int32(9)]
        RB[i + n * Int32(78)] = RB[i + n * Int32(78)]*C[i + n * Int32(12)]*C[i + n * Int32(1)]
        RB[i + n * Int32(79)] = RB[i + n * Int32(79)]*C[i + n * Int32(5)]
        RB[i + n * Int32(80)] = RB[i + n * Int32(80)]*C[i + n * Int32(5)]
        RB[i + n * Int32(81)] = RB[i + n * Int32(81)]*C[i + n * Int32(2)]
        RB[i + n * Int32(82)] = RB[i + n * Int32(82)]*C[i + n * Int32(4)]*C[i + n * Int32(12)]
        RB[i + n * Int32(83)] = RB[i + n * Int32(83)]*C[i + n * Int32(9)]*C[i + n * Int32(3)]
        RB[i + n * Int32(84)] = RB[i + n * Int32(84)]*C[i + n * Int32(4)]
        RB[i + n * Int32(85)] = RB[i + n * Int32(85)]*C[i + n * Int32(9)]*C[i + n * Int32(6)]
        RB[i + n * Int32(86)] = RB[i + n * Int32(86)]*C[i + n * Int32(1)]
        RB[i + n * Int32(87)] = RB[i + n * Int32(87)]*C[i + n * Int32(9)]*C[i + n * Int32(10)]
        RB[i + n * Int32(88)] = RB[i + n * Int32(88)]*C[i + n * Int32(18)]
        RB[i + n * Int32(89)] = RB[i + n * Int32(89)]*C[i + n * Int32(9)]
        RB[i + n * Int32(90)] = RB[i + n * Int32(90)]*C[i + n * Int32(14)]*C[i + n * Int32(1)]
        RB[i + n * Int32(91)] = RB[i + n * Int32(91)]*C[i + n * Int32(14)]*C[i + n * Int32(1)]
        RB[i + n * Int32(92)] = RB[i + n * Int32(92)]*C[i + n * Int32(15)]
        RB[i + n * Int32(93)] = RB[i + n * Int32(93)]*C[i + n * Int32(1)]
        RB[i + n * Int32(94)] = RB[i + n * Int32(94)]*C[i + n * Int32(14)]*C[i + n * Int32(10)]
        RB[i + n * Int32(95)] = RB[i + n * Int32(95)]*C[i + n * Int32(12)]*C[i + n * Int32(0)]
        RB[i + n * Int32(96)] = RB[i + n * Int32(96)]*C[i + n * Int32(8)]*C[i + n * Int32(4)]
        RB[i + n * Int32(97)] = RB[i + n * Int32(97)]*C[i + n * Int32(5)]
        RB[i + n * Int32(98)] = RB[i + n * Int32(98)]*C[i + n * Int32(12)]*C[i + n * Int32(4)]
        RB[i + n * Int32(99)] = RB[i + n * Int32(99)]*C[i + n * Int32(12)]*C[i + n * Int32(5)]
        RB[i + n * Int32(100)] = RB[i + n * Int32(100)]*C[i + n * Int32(12)]*C[i + n * Int32(6)]
        RB[i + n * Int32(101)] = RB[i + n * Int32(101)]*C[i + n * Int32(8)]*C[i + n * Int32(0)]
        RB[i + n * Int32(102)] = RB[i + n * Int32(102)]*C[i + n * Int32(8)]*C[i + n * Int32(4)]
        RB[i + n * Int32(103)] = RB[i + n * Int32(103)]*C[i + n * Int32(8)]*C[i + n * Int32(5)]
        RB[i + n * Int32(104)] = RB[i + n * Int32(104)]*C[i + n * Int32(14)]*C[i + n * Int32(1)]
        RB[i + n * Int32(105)] = RB[i + n * Int32(105)]*C[i + n * Int32(8)]*C[i + n * Int32(8)]
        RB[i + n * Int32(106)] = RB[i + n * Int32(106)]*C[i + n * Int32(8)]*C[i + n * Int32(8)]
        RB[i + n * Int32(107)] = RB[i + n * Int32(107)]*C[i + n * Int32(10)]
        RB[i + n * Int32(108)] = RB[i + n * Int32(108)]*C[i + n * Int32(1)]*C[i + n * Int32(10)]*C[i + n * Int32(10)]
        RB[i + n * Int32(109)] = RB[i + n * Int32(109)]*C[i + n * Int32(4)]*C[i + n * Int32(10)]*C[i + n * Int32(10)]
        RB[i + n * Int32(110)] = RB[i + n * Int32(110)]*C[i + n * Int32(13)]*C[i + n * Int32(10)]
        RB[i + n * Int32(111)] = RB[i + n * Int32(111)]*C[i + n * Int32(10)]
        RB[i + n * Int32(112)] = RB[i + n * Int32(112)]*C[i + n * Int32(13)]*C[i + n * Int32(10)]*C[i + n * Int32(10)]
        RB[i + n * Int32(114)] = RB[i + n * Int32(114)]*C[i + n * Int32(13)]*C[i + n * Int32(1)]
        RB[i + n * Int32(115)] = RB[i + n * Int32(115)]*C[i + n * Int32(16)]*C[i + n * Int32(1)]
        RB[i + n * Int32(116)] = RB[i + n * Int32(116)]*C[i + n * Int32(10)]
        RB[i + n * Int32(117)] = RB[i + n * Int32(117)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RB[i + n * Int32(118)] = RB[i + n * Int32(118)]*C[i + n * Int32(8)]*C[i + n * Int32(10)]
        RB[i + n * Int32(119)] = RB[i + n * Int32(119)]*C[i + n * Int32(10)]
        RB[i + n * Int32(121)] = RB[i + n * Int32(121)]*C[i + n * Int32(13)]*C[i + n * Int32(1)]
        RB[i + n * Int32(122)] = RB[i + n * Int32(122)]*C[i + n * Int32(10)]
        RB[i + n * Int32(123)] = RB[i + n * Int32(123)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RB[i + n * Int32(124)] = RB[i + n * Int32(124)]*C[i + n * Int32(11)]
        RB[i + n * Int32(126)] = RB[i + n * Int32(126)]*C[i + n * Int32(16)]*C[i + n * Int32(0)]
        RB[i + n * Int32(127)] = RB[i + n * Int32(127)]*C[i + n * Int32(8)]*C[i + n * Int32(10)]
        RB[i + n * Int32(128)] = RB[i + n * Int32(128)]*C[i + n * Int32(16)]*C[i + n * Int32(4)]
        RB[i + n * Int32(129)] = RB[i + n * Int32(129)]*C[i + n * Int32(11)]
        RB[i + n * Int32(130)] = RB[i + n * Int32(130)]*C[i + n * Int32(16)]*C[i + n * Int32(5)]
        RB[i + n * Int32(131)] = RB[i + n * Int32(131)]*C[i + n * Int32(14)]
        RB[i + n * Int32(132)] = RB[i + n * Int32(132)]*C[i + n * Int32(13)]*C[i + n * Int32(0)]
        RB[i + n * Int32(133)] = RB[i + n * Int32(133)]*C[i + n * Int32(0)]
        RB[i + n * Int32(134)] = RB[i + n * Int32(134)]*C[i + n * Int32(17)]*C[i + n * Int32(1)]
        RB[i + n * Int32(135)] = RB[i + n * Int32(135)]*C[i + n * Int32(8)]*C[i + n * Int32(10)]
        RB[i + n * Int32(136)] = RB[i + n * Int32(136)]*C[i + n * Int32(13)]*C[i + n * Int32(5)]
        RB[i + n * Int32(137)] = RB[i + n * Int32(137)]*C[i + n * Int32(13)]*C[i + n * Int32(6)]
        RB[i + n * Int32(138)] = RB[i + n * Int32(138)]*C[i + n * Int32(2)]
        RB[i + n * Int32(139)] = RB[i + n * Int32(139)]*C[i + n * Int32(12)]
        RB[i + n * Int32(140)] = RB[i + n * Int32(140)]*C[i + n * Int32(4)]
        RB[i + n * Int32(141)] = RB[i + n * Int32(141)]*C[i + n * Int32(14)]*C[i + n * Int32(6)]
        RB[i + n * Int32(142)] = RB[i + n * Int32(142)]*C[i + n * Int32(14)]*C[i + n * Int32(10)]
        RB[i + n * Int32(143)] = RB[i + n * Int32(143)]*C[i + n * Int32(13)]*C[i + n * Int32(9)]
        RB[i + n * Int32(144)] = RB[i + n * Int32(144)]*C[i + n * Int32(20)]
        RB[i + n * Int32(145)] = RB[i + n * Int32(145)]*C[i + n * Int32(19)]*C[i + n * Int32(1)]
        RB[i + n * Int32(146)] = RB[i + n * Int32(146)]*C[i + n * Int32(8)]*C[i + n * Int32(10)]
        RB[i + n * Int32(147)] = RB[i + n * Int32(147)]*C[i + n * Int32(18)]
        RB[i + n * Int32(148)] = RB[i + n * Int32(148)]*C[i + n * Int32(8)]
        RB[i + n * Int32(149)] = RB[i + n * Int32(149)]*C[i + n * Int32(17)]*C[i + n * Int32(0)]
        RB[i + n * Int32(150)] = RB[i + n * Int32(150)]*C[i + n * Int32(17)]*C[i + n * Int32(4)]
        RB[i + n * Int32(151)] = RB[i + n * Int32(151)]*C[i + n * Int32(17)]*C[i + n * Int32(5)]
        RB[i + n * Int32(152)] = RB[i + n * Int32(152)]*C[i + n * Int32(17)]*C[i + n * Int32(6)]
        RB[i + n * Int32(153)] = RB[i + n * Int32(153)]*C[i + n * Int32(12)]*C[i + n * Int32(10)]*C[i + n * Int32(4)]
        RB[i + n * Int32(154)] = RB[i + n * Int32(154)]*C[i + n * Int32(0)]
        RB[i + n * Int32(156)] = RB[i + n * Int32(156)]*C[i + n * Int32(0)]
        RB[i + n * Int32(157)] = RB[i + n * Int32(157)]*C[i + n * Int32(4)]
        RB[i + n * Int32(158)] = RB[i + n * Int32(158)]*C[i + n * Int32(8)]
        RB[i + n * Int32(159)] = RB[i + n * Int32(159)]*C[i + n * Int32(12)]
        RB[i + n * Int32(160)] = RB[i + n * Int32(160)]*C[i + n * Int32(5)]
        RB[i + n * Int32(161)] = RB[i + n * Int32(161)]*C[i + n * Int32(6)]
        RB[i + n * Int32(162)] = RB[i + n * Int32(162)]*C[i + n * Int32(18)]*C[i + n * Int32(4)]
        RB[i + n * Int32(163)] = RB[i + n * Int32(163)]*C[i + n * Int32(10)]
        RB[i + n * Int32(164)] = RB[i + n * Int32(164)]*C[i + n * Int32(19)]*C[i + n * Int32(1)]
        RB[i + n * Int32(165)] = RB[i + n * Int32(165)]*C[i + n * Int32(9)]
        RB[i + n * Int32(166)] = RB[i + n * Int32(166)]*C[i + n * Int32(19)]*C[i + n * Int32(1)]
        RB[i + n * Int32(167)] = RB[i + n * Int32(167)]*C[i + n * Int32(9)]
        RB[i + n * Int32(169)] = RB[i + n * Int32(169)]*C[i + n * Int32(15)]
        RB[i + n * Int32(170)] = RB[i + n * Int32(170)]*C[i + n * Int32(14)]*C[i + n * Int32(0)]
        RB[i + n * Int32(171)] = RB[i + n * Int32(171)]*C[i + n * Int32(8)]*C[i + n * Int32(12)]
        RB[i + n * Int32(172)] = RB[i + n * Int32(172)]*C[i + n * Int32(18)]*C[i + n * Int32(1)]
        RB[i + n * Int32(173)] = RB[i + n * Int32(173)]*C[i + n * Int32(14)]*C[i + n * Int32(6)]
        RB[i + n * Int32(174)] = RB[i + n * Int32(174)]*C[i + n * Int32(15)]*C[i + n * Int32(3)]
        RB[i + n * Int32(175)] = RB[i + n * Int32(175)]*C[i + n * Int32(14)]*C[i + n * Int32(7)]
        RB[i + n * Int32(176)] = RB[i + n * Int32(176)]*C[i + n * Int32(8)]*C[i + n * Int32(12)]*C[i + n * Int32(4)]
        RB[i + n * Int32(177)] = RB[i + n * Int32(177)]*C[i + n * Int32(15)]*C[i + n * Int32(6)]
        RB[i + n * Int32(178)] = RB[i + n * Int32(178)]*C[i + n * Int32(15)]*C[i + n * Int32(10)]
        RB[i + n * Int32(179)] = RB[i + n * Int32(179)]*C[i + n * Int32(0)]
        RB[i + n * Int32(180)] = RB[i + n * Int32(180)]*C[i + n * Int32(4)]
        RB[i + n * Int32(181)] = RB[i + n * Int32(181)]*C[i + n * Int32(5)]
        RB[i + n * Int32(182)] = RB[i + n * Int32(182)]*C[i + n * Int32(8)]
        RB[i + n * Int32(183)] = RB[i + n * Int32(183)]*C[i + n * Int32(9)]
        RB[i + n * Int32(184)] = RB[i + n * Int32(184)]*C[i + n * Int32(20)]
        RB[i + n * Int32(185)] = RB[i + n * Int32(185)]*C[i + n * Int32(9)]
        RB[i + n * Int32(186)] = RB[i + n * Int32(186)]*C[i + n * Int32(20)]*C[i + n * Int32(3)]
        RB[i + n * Int32(187)] = RB[i + n * Int32(187)]*C[i + n * Int32(4)]*C[i + n * Int32(12)]
        RB[i + n * Int32(188)] = RB[i + n * Int32(188)]*C[i + n * Int32(20)]*C[i + n * Int32(10)]
        RB[i + n * Int32(190)] = RB[i + n * Int32(190)]*C[i + n * Int32(14)]*C[i + n * Int32(8)]
        RB[i + n * Int32(191)] = RB[i + n * Int32(191)]*C[i + n * Int32(19)]*C[i + n * Int32(0)]
        RB[i + n * Int32(192)] = RB[i + n * Int32(192)]*C[i + n * Int32(17)]*C[i + n * Int32(8)]*C[i + n * Int32(1)]
        RB[i + n * Int32(194)] = RB[i + n * Int32(194)]*C[i + n * Int32(19)]*C[i + n * Int32(4)]
        RB[i + n * Int32(195)] = RB[i + n * Int32(195)]*C[i + n * Int32(19)]*C[i + n * Int32(5)]
        RB[i + n * Int32(196)] = RB[i + n * Int32(196)]*C[i + n * Int32(19)]*C[i + n * Int32(7)]
        RB[i + n * Int32(197)] = RB[i + n * Int32(197)]*C[i + n * Int32(19)]*C[i + n * Int32(9)]
        RB[i + n * Int32(198)] = RB[i + n * Int32(198)]*C[i + n * Int32(8)]
        RB[i + n * Int32(199)] = RB[i + n * Int32(199)]*C[i + n * Int32(20)]*C[i + n * Int32(0)]
        RB[i + n * Int32(200)] = RB[i + n * Int32(200)]*C[i + n * Int32(12)]
        RB[i + n * Int32(201)] = RB[i + n * Int32(201)]*C[i + n * Int32(20)]*C[i + n * Int32(5)]
        RB[i + n * Int32(202)] = RB[i + n * Int32(202)]*C[i + n * Int32(20)]*C[i + n * Int32(6)]
        RB[i + n * Int32(203)] = RB[i + n * Int32(203)]*C[i + n * Int32(4)]*C[i + n * Int32(12)]
        RB[i + n * Int32(204)] = RB[i + n * Int32(204)]*C[i + n * Int32(9)]*C[i + n * Int32(20)]
        RB[i + n * Int32(205)] = RB[i + n * Int32(205)]*C[i + n * Int32(19)]*C[i + n * Int32(8)]
    end
    return nothing
end

@inline function qssa_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        # real DEN
        RF[i + n * Int32(56)] = R(0.0)
        RF[i + n * Int32(57)] = R(0.0)
        RF[i + n * Int32(142)] = R(0.0)
        RF[i + n * Int32(178)] = R(0.0)
        RB[i + n * Int32(193)] = R(0.0)
        RF[i + n * Int32(205)] = R(0.0)
        DEN = R(+RF[i + n * Int32(33)] +RF[i + n * Int32(34)] +RF[i + n * Int32(35)] +RF[i + n * Int32(36)] +RF[i + n * Int32(37)] +RF[i + n * Int32(38)] +RF[i + n * Int32(39)] +RF[i + n * Int32(76)] +RF[i + n * Int32(86)] +RF[i + n * Int32(104)] +RF[i + n * Int32(110)] +RB[i + n * Int32(53)] +RB[i + n * Int32(59)])
        A[i + n * Int32((((1)*11 + 0)) - 1)] = DIV((+RB[i + n * Int32(33)] +RB[i + n * Int32(36)] +RB[i + n * Int32(38)] +RB[i + n * Int32(56)] +RB[i + n * Int32(76)] +RB[i + n * Int32(104)] +RB[i + n * Int32(110)]), DEN)
        A[i + n * Int32((((1)*11 + 2)) - 1)] = DIV((+RB[i + n * Int32(35)] +RF[i + n * Int32(53)]), DEN)
        A[i + n * Int32((((1)*11 + 3)) - 1)] = DIV((+RF[i + n * Int32(59)]), DEN)
        A[i + n * Int32((((1)*11 + 4)) - 1)] = DIV((+RB[i + n * Int32(34)] +RB[i + n * Int32(37)] +RB[i + n * Int32(39)]), DEN)
        A[i + n * Int32((((1)*11 + 7)) - 1)] = DIV((+RB[i + n * Int32(86)]), DEN)
        DEN = R(+RF[i + n * Int32(47)] +RF[i + n * Int32(48)] +RF[i + n * Int32(49)] +RF[i + n * Int32(50)] +RF[i + n * Int32(51)] +RF[i + n * Int32(52)] +RF[i + n * Int32(53)] +RF[i + n * Int32(54)] +RF[i + n * Int32(55)] +RF[i + n * Int32(90)] +RF[i + n * Int32(105)] +RF[i + n * Int32(111)] +RF[i + n * Int32(164)] +RB[i + n * Int32(35)] +RB[i + n * Int32(58)] +RB[i + n * Int32(66)] +RB[i + n * Int32(67)] +RB[i + n * Int32(68)] +RB[i + n * Int32(79)] +RB[i + n * Int32(116)] +RB[i + n * Int32(122)] +RB[i + n * Int32(124)] +RB[i + n * Int32(129)] +RB[i + n * Int32(159)])
        A[i + n * Int32((((2)*11 + 0)) - 1)] = DIV((+RB[i + n * Int32(47)] +RB[i + n * Int32(48)] +RB[i + n * Int32(51)] +RB[i + n * Int32(52)] +RB[i + n * Int32(54)] +RB[i + n * Int32(55)] +RB[i + n * Int32(56)] +RB[i + n * Int32(57)] +RB[i + n * Int32(57)] +RF[i + n * Int32(79)] +RB[i + n * Int32(90)] +RB[i + n * Int32(105)] +RF[i + n * Int32(116)] +RF[i + n * Int32(129)] +RF[i + n * Int32(159)] +RB[i + n * Int32(164)]), DEN)
        A[i + n * Int32((((2)*11 + 1)) - 1)] = DIV((+RF[i + n * Int32(35)] +RB[i + n * Int32(53)]), DEN)
        A[i + n * Int32((((2)*11 + 3)) - 1)] = DIV((+RF[i + n * Int32(58)] +RF[i + n * Int32(66)] +RF[i + n * Int32(67)] +RF[i + n * Int32(68)]), DEN)
        A[i + n * Int32((((2)*11 + 4)) - 1)] = DIV((+RB[i + n * Int32(49)] +RB[i + n * Int32(50)]), DEN)
        A[i + n * Int32((((2)*11 + 6)) - 1)] = DIV((+RF[i + n * Int32(122)] +RF[i + n * Int32(124)]), DEN)
        A[i + n * Int32((((2)*11 + 7)) - 1)] = DIV((+RB[i + n * Int32(111)]), DEN)
        DEN = R(+RF[i + n * Int32(58)] +RF[i + n * Int32(59)] +RF[i + n * Int32(60)] +RF[i + n * Int32(61)] +RF[i + n * Int32(62)] +RF[i + n * Int32(63)] +RF[i + n * Int32(64)] +RF[i + n * Int32(65)] +RF[i + n * Int32(66)] +RF[i + n * Int32(67)] +RF[i + n * Int32(68)] +RF[i + n * Int32(69)] +RF[i + n * Int32(91)] +RF[i + n * Int32(106)] +RF[i + n * Int32(165)] +RF[i + n * Int32(166)] +RF[i + n * Int32(182)] +RB[i + n * Int32(80)] +RB[i + n * Int32(97)] +RB[i + n * Int32(107)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV((+RB[i + n * Int32(60)] +RB[i + n * Int32(62)] +RB[i + n * Int32(63)] +RB[i + n * Int32(64)] +RB[i + n * Int32(65)] +RB[i + n * Int32(69)] +RF[i + n * Int32(80)] +RB[i + n * Int32(91)] +RB[i + n * Int32(106)] +RF[i + n * Int32(107)] +RB[i + n * Int32(166)]), DEN)
        A[i + n * Int32((((3)*11 + 1)) - 1)] = DIV((+RB[i + n * Int32(59)]), DEN)
        A[i + n * Int32((((3)*11 + 2)) - 1)] = DIV((+RB[i + n * Int32(58)] +RB[i + n * Int32(66)] +RB[i + n * Int32(67)] +RB[i + n * Int32(68)]), DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV((+RB[i + n * Int32(61)]), DEN)
        A[i + n * Int32((((3)*11 + 5)) - 1)] = DIV((+RF[i + n * Int32(97)]), DEN)
        A[i + n * Int32((((3)*11 + 6)) - 1)] = DIV((+RB[i + n * Int32(165)]), DEN)
        A[i + n * Int32((((3)*11 + 8)) - 1)] = DIV((+RB[i + n * Int32(182)]), DEN)
        DEN = R(+RF[i + n * Int32(40)] +RF[i + n * Int32(41)] +RF[i + n * Int32(42)] +RF[i + n * Int32(43)] +RF[i + n * Int32(44)] +RF[i + n * Int32(45)] +RF[i + n * Int32(46)] +RF[i + n * Int32(87)] +RF[i + n * Int32(88)] +RF[i + n * Int32(119)] +RF[i + n * Int32(163)] +RF[i + n * Int32(188)] +RB[i + n * Int32(34)] +RB[i + n * Int32(37)] +RB[i + n * Int32(39)] +RB[i + n * Int32(49)] +RB[i + n * Int32(50)] +RB[i + n * Int32(61)] +RB[i + n * Int32(71)] +RB[i + n * Int32(72)] +RB[i + n * Int32(73)] +RB[i + n * Int32(74)] +RB[i + n * Int32(75)] +RB[i + n * Int32(89)] +RB[i + n * Int32(139)] +RB[i + n * Int32(148)] +RB[i + n * Int32(158)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV((+RB[i + n * Int32(40)] +RB[i + n * Int32(41)] +RB[i + n * Int32(42)] +RB[i + n * Int32(43)] +RB[i + n * Int32(44)] +RB[i + n * Int32(45)] +RB[i + n * Int32(46)] +RF[i + n * Int32(71)] +RF[i + n * Int32(72)] +RF[i + n * Int32(73)] +RF[i + n * Int32(74)] +RF[i + n * Int32(75)] +RB[i + n * Int32(87)] +RB[i + n * Int32(88)] +RF[i + n * Int32(89)] +RB[i + n * Int32(142)] +RF[i + n * Int32(158)] +RB[i + n * Int32(178)] +RB[i + n * Int32(188)] +RF[i + n * Int32(193)]), DEN)
        A[i + n * Int32((((4)*11 + 1)) - 1)] = DIV((+RF[i + n * Int32(34)] +RF[i + n * Int32(37)] +RF[i + n * Int32(39)]), DEN)
        A[i + n * Int32((((4)*11 + 2)) - 1)] = DIV((+RF[i + n * Int32(49)] +RF[i + n * Int32(50)]), DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV((+RF[i + n * Int32(61)]), DEN)
        A[i + n * Int32((((4)*11 + 7)) - 1)] = DIV((+RB[i + n * Int32(119)] +RF[i + n * Int32(139)]), DEN)
        A[i + n * Int32((((4)*11 + 8)) - 1)] = DIV((+RB[i + n * Int32(163)]), DEN)
        A[i + n * Int32((((4)*11 + 9)) - 1)] = DIV((+RF[i + n * Int32(148)]), DEN)
        DEN = R(+RF[i + n * Int32(95)] +RF[i + n * Int32(96)] +RF[i + n * Int32(97)] +RF[i + n * Int32(98)] +RF[i + n * Int32(99)] +RF[i + n * Int32(100)] +RB[i + n * Int32(70)] +RB[i + n * Int32(81)] +RB[i + n * Int32(84)])
        A[i + n * Int32((((5)*11 + 0)) - 1)] = DIV((+RF[i + n * Int32(70)] +RF[i + n * Int32(81)] +RF[i + n * Int32(84)] +RB[i + n * Int32(95)] +RB[i + n * Int32(96)] +RB[i + n * Int32(98)] +RB[i + n * Int32(99)] +RB[i + n * Int32(100)]), DEN)
        A[i + n * Int32((((5)*11 + 3)) - 1)] = DIV((+RB[i + n * Int32(97)]), DEN)
        DEN = R(+RF[i + n * Int32(121)] +RF[i + n * Int32(122)] +RF[i + n * Int32(123)] +RF[i + n * Int32(124)] +RB[i + n * Int32(113)] +RB[i + n * Int32(133)] +RB[i + n * Int32(154)] +RB[i + n * Int32(165)] +RB[i + n * Int32(185)])
        A[i + n * Int32((((6)*11 + 0)) - 1)] = DIV((+RF[i + n * Int32(113)] +RB[i + n * Int32(121)] +RB[i + n * Int32(123)] +RF[i + n * Int32(154)] +RF[i + n * Int32(185)]), DEN)
        A[i + n * Int32((((6)*11 + 2)) - 1)] = DIV((+RB[i + n * Int32(122)] +RB[i + n * Int32(124)]), DEN)
        A[i + n * Int32((((6)*11 + 3)) - 1)] = DIV((+RF[i + n * Int32(165)]), DEN)
        A[i + n * Int32((((6)*11 + 7)) - 1)] = DIV((+RF[i + n * Int32(133)]), DEN)
        DEN = R(+RF[i + n * Int32(114)] +RF[i + n * Int32(131)] +RF[i + n * Int32(132)] +RF[i + n * Int32(133)] +RF[i + n * Int32(134)] +RF[i + n * Int32(135)] +RF[i + n * Int32(136)] +RF[i + n * Int32(137)] +RF[i + n * Int32(138)] +RF[i + n * Int32(139)] +RF[i + n * Int32(140)] +RF[i + n * Int32(141)] +RF[i + n * Int32(143)] +RF[i + n * Int32(144)] +RF[i + n * Int32(145)] +RB[i + n * Int32(86)] +RB[i + n * Int32(111)] +RB[i + n * Int32(119)] +RB[i + n * Int32(156)] +RB[i + n * Int32(157)] +RB[i + n * Int32(160)] +RB[i + n * Int32(161)] +RB[i + n * Int32(167)] +RB[i + n * Int32(187)])
        A[i + n * Int32((((7)*11 + 0)) - 1)] = DIV((+RB[i + n * Int32(114)] +RB[i + n * Int32(131)] +RB[i + n * Int32(132)] +RB[i + n * Int32(134)] +RB[i + n * Int32(135)] +RB[i + n * Int32(136)] +RB[i + n * Int32(137)] +RB[i + n * Int32(141)] +RB[i + n * Int32(142)] +RB[i + n * Int32(143)] +RB[i + n * Int32(144)] +RB[i + n * Int32(145)] +RF[i + n * Int32(156)] +RF[i + n * Int32(157)] +RF[i + n * Int32(160)] +RF[i + n * Int32(161)] +RF[i + n * Int32(167)] +RF[i + n * Int32(187)] +RB[i + n * Int32(205)]), DEN)
        A[i + n * Int32((((7)*11 + 1)) - 1)] = DIV((+RF[i + n * Int32(86)]), DEN)
        A[i + n * Int32((((7)*11 + 2)) - 1)] = DIV((+RF[i + n * Int32(111)]), DEN)
        A[i + n * Int32((((7)*11 + 4)) - 1)] = DIV((+RF[i + n * Int32(119)] +RB[i + n * Int32(139)]), DEN)
        A[i + n * Int32((((7)*11 + 6)) - 1)] = DIV((+RB[i + n * Int32(133)]), DEN)
        A[i + n * Int32((((7)*11 + 9)) - 1)] = DIV((+RB[i + n * Int32(138)] +RB[i + n * Int32(140)]), DEN)
        DEN = R(+RF[i + n * Int32(169)] +RF[i + n * Int32(170)] +RF[i + n * Int32(171)] +RF[i + n * Int32(172)] +RF[i + n * Int32(173)] +RF[i + n * Int32(174)] +RF[i + n * Int32(175)] +RF[i + n * Int32(176)] +RF[i + n * Int32(177)] +RB[i + n * Int32(93)] +RB[i + n * Int32(155)] +RB[i + n * Int32(163)] +RB[i + n * Int32(179)] +RB[i + n * Int32(180)] +RB[i + n * Int32(181)] +RB[i + n * Int32(182)] +RB[i + n * Int32(183)] +RB[i + n * Int32(198)] +RB[i + n * Int32(200)] +RB[i + n * Int32(203)])
        A[i + n * Int32((((8)*11 + 0)) - 1)] = DIV((+RF[i + n * Int32(93)] +RF[i + n * Int32(155)] +RB[i + n * Int32(169)] +RB[i + n * Int32(170)] +RB[i + n * Int32(171)] +RB[i + n * Int32(172)] +RB[i + n * Int32(173)] +RB[i + n * Int32(174)] +RB[i + n * Int32(175)] +RB[i + n * Int32(176)] +RB[i + n * Int32(177)] +RB[i + n * Int32(178)] +RF[i + n * Int32(179)] +RF[i + n * Int32(180)] +RF[i + n * Int32(181)] +RF[i + n * Int32(183)] +RF[i + n * Int32(193)] +RB[i + n * Int32(205)]), DEN)
        A[i + n * Int32((((8)*11 + 3)) - 1)] = DIV((+RF[i + n * Int32(182)]), DEN)
        A[i + n * Int32((((8)*11 + 4)) - 1)] = DIV((+RF[i + n * Int32(163)]), DEN)
        A[i + n * Int32((((8)*11 + 10)) - 1)] = DIV((+RF[i + n * Int32(198)] +RF[i + n * Int32(200)] +RF[i + n * Int32(203)]), DEN)
        DEN = R(+RF[i + n * Int32(146)] +RF[i + n * Int32(147)] +RF[i + n * Int32(148)] +RF[i + n * Int32(149)] +RF[i + n * Int32(150)] +RF[i + n * Int32(151)] +RF[i + n * Int32(152)] +RF[i + n * Int32(153)] +RB[i + n * Int32(125)] +RB[i + n * Int32(138)] +RB[i + n * Int32(140)])
        A[i + n * Int32((((9)*11 + 0)) - 1)] = DIV((+RF[i + n * Int32(125)] +RB[i + n * Int32(146)] +RB[i + n * Int32(147)] +RB[i + n * Int32(149)] +RB[i + n * Int32(150)] +RB[i + n * Int32(151)] +RB[i + n * Int32(152)] +RB[i + n * Int32(153)]), DEN)
        A[i + n * Int32((((9)*11 + 4)) - 1)] = DIV((+RB[i + n * Int32(148)]), DEN)
        A[i + n * Int32((((9)*11 + 7)) - 1)] = DIV((+RF[i + n * Int32(138)] +RF[i + n * Int32(140)]), DEN)
        DEN = R(+RF[i + n * Int32(198)] +RF[i + n * Int32(199)] +RF[i + n * Int32(200)] +RF[i + n * Int32(201)] +RF[i + n * Int32(202)] +RF[i + n * Int32(203)] +RF[i + n * Int32(204)] +RB[i + n * Int32(168)] +RB[i + n * Int32(189)])
        A[i + n * Int32((((10)*11 + 0)) - 1)] = DIV((+RF[i + n * Int32(168)] +RF[i + n * Int32(189)] +RB[i + n * Int32(199)] +RB[i + n * Int32(201)] +RB[i + n * Int32(202)] +RB[i + n * Int32(204)]), DEN)
        A[i + n * Int32((((10)*11 + 8)) - 1)] = DIV((+RB[i + n * Int32(198)] +RB[i + n * Int32(200)] +RB[i + n * Int32(203)]), DEN)
    end
    return nothing
end

@inline function qssab_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        # real DEN
        A[i + n * Int32((((8)*11 + 0)) - 1)] = A[i + n * Int32((((8)*11 + 0)) - 1)] + A[i + n * Int32((((8)*11 + 10)) - 1)]*A[i + n * Int32((((10)*11 + 0)) - 1)]
        DEN = R(1 -A[i + n * Int32((((8)*11 + 10)) - 1)]*A[i + n * Int32((((10)*11 + 8)) - 1)])
        A[i + n * Int32((((8)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((8)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((8)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((8)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((8)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((8)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 5)) - 1)]*A[i + n * Int32((((5)*11 + 0)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 5)) - 1)]*A[i + n * Int32((((5)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 8)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 8)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 6)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 6)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 0)) - 1)]
        A[i + n * Int32((((4)*11 + 7)) - 1)] = A[i + n * Int32((((4)*11 + 7)) - 1)] + A[i + n * Int32((((4)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 7)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 8)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 8)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 0)) - 1)] = A[i + n * Int32((((7)*11 + 0)) - 1)] + A[i + n * Int32((((7)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 0)) - 1)]
        A[i + n * Int32((((7)*11 + 4)) - 1)] = A[i + n * Int32((((7)*11 + 4)) - 1)] + A[i + n * Int32((((7)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 4)) - 1)]
        DEN = R(1 -A[i + n * Int32((((7)*11 + 9)) - 1)]*A[i + n * Int32((((9)*11 + 7)) - 1)])
        A[i + n * Int32((((7)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 6)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 6)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 0)) - 1)]
        A[i + n * Int32((((3)*11 + 7)) - 1)] = A[i + n * Int32((((3)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 7)) - 1)]
        A[i + n * Int32((((3)*11 + 2)) - 1)] = A[i + n * Int32((((3)*11 + 2)) - 1)] + A[i + n * Int32((((3)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 2)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 8)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 8)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 0)) - 1)] = A[i + n * Int32((((7)*11 + 0)) - 1)] + A[i + n * Int32((((7)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 0)) - 1)]
        A[i + n * Int32((((7)*11 + 3)) - 1)] = A[i + n * Int32((((7)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 3)) - 1)]
        A[i + n * Int32((((7)*11 + 2)) - 1)] = A[i + n * Int32((((7)*11 + 2)) - 1)] + A[i + n * Int32((((7)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 2)) - 1)]
        DEN = R(1 -A[i + n * Int32((((7)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 7)) - 1)])
        A[i + n * Int32((((7)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 0)) - 1)] = A[i + n * Int32((((2)*11 + 0)) - 1)] + A[i + n * Int32((((2)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 0)) - 1)]
        A[i + n * Int32((((2)*11 + 3)) - 1)] = A[i + n * Int32((((2)*11 + 3)) - 1)] + A[i + n * Int32((((2)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 3)) - 1)]
        A[i + n * Int32((((2)*11 + 7)) - 1)] = A[i + n * Int32((((2)*11 + 7)) - 1)] + A[i + n * Int32((((2)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 7)) - 1)]
        DEN = R(1 -A[i + n * Int32((((2)*11 + 6)) - 1)]*A[i + n * Int32((((6)*11 + 2)) - 1)])
        A[i + n * Int32((((2)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 0)) - 1)]
        A[i + n * Int32((((4)*11 + 3)) - 1)] = A[i + n * Int32((((4)*11 + 3)) - 1)] + A[i + n * Int32((((4)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 3)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 0)) - 1)]
        A[i + n * Int32((((3)*11 + 4)) - 1)] = A[i + n * Int32((((3)*11 + 4)) - 1)] + A[i + n * Int32((((3)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 4)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 8)) - 1)]*A[i + n * Int32((((8)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 1)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 1)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 0)) - 1)]
        A[i + n * Int32((((4)*11 + 3)) - 1)] = A[i + n * Int32((((4)*11 + 3)) - 1)] + A[i + n * Int32((((4)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 3)) - 1)]
        A[i + n * Int32((((4)*11 + 7)) - 1)] = A[i + n * Int32((((4)*11 + 7)) - 1)] + A[i + n * Int32((((4)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 7)) - 1)]
        A[i + n * Int32((((4)*11 + 2)) - 1)] = A[i + n * Int32((((4)*11 + 2)) - 1)] + A[i + n * Int32((((4)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 2)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 0)) - 1)]
        A[i + n * Int32((((3)*11 + 4)) - 1)] = A[i + n * Int32((((3)*11 + 4)) - 1)] + A[i + n * Int32((((3)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 4)) - 1)]
        A[i + n * Int32((((3)*11 + 7)) - 1)] = A[i + n * Int32((((3)*11 + 7)) - 1)] + A[i + n * Int32((((3)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 7)) - 1)]
        A[i + n * Int32((((3)*11 + 2)) - 1)] = A[i + n * Int32((((3)*11 + 2)) - 1)] + A[i + n * Int32((((3)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 2)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 0)) - 1)] = A[i + n * Int32((((7)*11 + 0)) - 1)] + A[i + n * Int32((((7)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 0)) - 1)]
        A[i + n * Int32((((7)*11 + 4)) - 1)] = A[i + n * Int32((((7)*11 + 4)) - 1)] + A[i + n * Int32((((7)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 4)) - 1)]
        A[i + n * Int32((((7)*11 + 3)) - 1)] = A[i + n * Int32((((7)*11 + 3)) - 1)] + A[i + n * Int32((((7)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 3)) - 1)]
        A[i + n * Int32((((7)*11 + 2)) - 1)] = A[i + n * Int32((((7)*11 + 2)) - 1)] + A[i + n * Int32((((7)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 2)) - 1)]
        DEN = R(1 -A[i + n * Int32((((7)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 7)) - 1)])
        A[i + n * Int32((((7)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 2)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 2)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 0)) - 1)] = A[i + n * Int32((((2)*11 + 0)) - 1)] + A[i + n * Int32((((2)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 0)) - 1)]
        A[i + n * Int32((((2)*11 + 4)) - 1)] = A[i + n * Int32((((2)*11 + 4)) - 1)] + A[i + n * Int32((((2)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 4)) - 1)]
        A[i + n * Int32((((2)*11 + 3)) - 1)] = A[i + n * Int32((((2)*11 + 3)) - 1)] + A[i + n * Int32((((2)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 3)) - 1)]
        A[i + n * Int32((((2)*11 + 7)) - 1)] = A[i + n * Int32((((2)*11 + 7)) - 1)] + A[i + n * Int32((((2)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 7)) - 1)]
        DEN = R(1 -A[i + n * Int32((((2)*11 + 1)) - 1)]*A[i + n * Int32((((1)*11 + 2)) - 1)])
        A[i + n * Int32((((2)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((2)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((2)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 0)) - 1)]
        A[i + n * Int32((((4)*11 + 3)) - 1)] = A[i + n * Int32((((4)*11 + 3)) - 1)] + A[i + n * Int32((((4)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 3)) - 1)]
        A[i + n * Int32((((4)*11 + 7)) - 1)] = A[i + n * Int32((((4)*11 + 7)) - 1)] + A[i + n * Int32((((4)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 7)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 0)) - 1)]
        A[i + n * Int32((((3)*11 + 4)) - 1)] = A[i + n * Int32((((3)*11 + 4)) - 1)] + A[i + n * Int32((((3)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 4)) - 1)]
        A[i + n * Int32((((3)*11 + 7)) - 1)] = A[i + n * Int32((((3)*11 + 7)) - 1)] + A[i + n * Int32((((3)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 7)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 7)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 7)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 0)) - 1)] = A[i + n * Int32((((7)*11 + 0)) - 1)] + A[i + n * Int32((((7)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 0)) - 1)]
        A[i + n * Int32((((7)*11 + 4)) - 1)] = A[i + n * Int32((((7)*11 + 4)) - 1)] + A[i + n * Int32((((7)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 4)) - 1)]
        A[i + n * Int32((((7)*11 + 3)) - 1)] = A[i + n * Int32((((7)*11 + 3)) - 1)] + A[i + n * Int32((((7)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 3)) - 1)]
        DEN = R(1 -A[i + n * Int32((((7)*11 + 2)) - 1)]*A[i + n * Int32((((2)*11 + 7)) - 1)])
        A[i + n * Int32((((7)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((7)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((7)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 0)) - 1)]
        A[i + n * Int32((((4)*11 + 3)) - 1)] = A[i + n * Int32((((4)*11 + 3)) - 1)] + A[i + n * Int32((((4)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 3)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 3)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 3)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 0)) - 1)] = A[i + n * Int32((((3)*11 + 0)) - 1)] + A[i + n * Int32((((3)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 0)) - 1)]
        A[i + n * Int32((((3)*11 + 4)) - 1)] = A[i + n * Int32((((3)*11 + 4)) - 1)] + A[i + n * Int32((((3)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 4)) - 1)]
        DEN = R(1 -A[i + n * Int32((((3)*11 + 7)) - 1)]*A[i + n * Int32((((7)*11 + 3)) - 1)])
        A[i + n * Int32((((3)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 0)) - 1)], DEN)
        A[i + n * Int32((((3)*11 + 4)) - 1)] = DIV(A[i + n * Int32((((3)*11 + 4)) - 1)], DEN)
        A[i + n * Int32((((4)*11 + 0)) - 1)] = A[i + n * Int32((((4)*11 + 0)) - 1)] + A[i + n * Int32((((4)*11 + 3)) - 1)]*A[i + n * Int32((((3)*11 + 0)) - 1)]
        DEN = R(1 -A[i + n * Int32((((4)*11 + 3)) - 1)]*A[i + n * Int32((((3)*11 + 4)) - 1)])
        A[i + n * Int32((((4)*11 + 0)) - 1)] = DIV(A[i + n * Int32((((4)*11 + 0)) - 1)], DEN)
    end
    return nothing
end

@inline function qssa2_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        xq4 = R(A[i + n * Int32((((4)*11 + 0)) - 1)])
        xq3 = R(A[i + n * Int32((((3)*11 + 0)) - 1)] +A[i + n * Int32((((3)*11 + 4)) - 1)]*xq4)
        xq7 = R(A[i + n * Int32((((7)*11 + 0)) - 1)] +A[i + n * Int32((((7)*11 + 4)) - 1)]*xq4 +A[i + n * Int32((((7)*11 + 3)) - 1)]*xq3)
        xq2 = R(A[i + n * Int32((((2)*11 + 0)) - 1)] +A[i + n * Int32((((2)*11 + 4)) - 1)]*xq4 +A[i + n * Int32((((2)*11 + 3)) - 1)]*xq3 +A[i + n * Int32((((2)*11 + 7)) - 1)]*xq7)
        xq1 = R(A[i + n * Int32((((1)*11 + 0)) - 1)] +A[i + n * Int32((((1)*11 + 4)) - 1)]*xq4 +A[i + n * Int32((((1)*11 + 3)) - 1)]*xq3 +A[i + n * Int32((((1)*11 + 7)) - 1)]*xq7 +A[i + n * Int32((((1)*11 + 2)) - 1)]*xq2)
        xq8 = R(A[i + n * Int32((((8)*11 + 0)) - 1)] +A[i + n * Int32((((8)*11 + 4)) - 1)]*xq4 +A[i + n * Int32((((8)*11 + 3)) - 1)]*xq3)
        xq6 = R(A[i + n * Int32((((6)*11 + 0)) - 1)] +A[i + n * Int32((((6)*11 + 3)) - 1)]*xq3 +A[i + n * Int32((((6)*11 + 7)) - 1)]*xq7 +A[i + n * Int32((((6)*11 + 2)) - 1)]*xq2)
        xq9 = R(A[i + n * Int32((((9)*11 + 0)) - 1)] +A[i + n * Int32((((9)*11 + 4)) - 1)]*xq4 +A[i + n * Int32((((9)*11 + 7)) - 1)]*xq7)
        xq5 = R(A[i + n * Int32((((5)*11 + 0)) - 1)] +A[i + n * Int32((((5)*11 + 3)) - 1)]*xq3)
        xq10 = R(A[i + n * Int32((((10)*11 + 0)) - 1)] +A[i + n * Int32((((10)*11 + 8)) - 1)]*xq8)
        RF[i + n * Int32(33)] = RF[i + n * Int32(33)]*xq1
        RF[i + n * Int32(34)] = RF[i + n * Int32(34)]*xq1
        RB[i + n * Int32(34)] = RB[i + n * Int32(34)]*xq4
        RF[i + n * Int32(35)] = RF[i + n * Int32(35)]*xq1
        RB[i + n * Int32(35)] = RB[i + n * Int32(35)]*xq2
        RF[i + n * Int32(36)] = RF[i + n * Int32(36)]*xq1
        RF[i + n * Int32(37)] = RF[i + n * Int32(37)]*xq1
        RB[i + n * Int32(37)] = RB[i + n * Int32(37)]*xq4
        RF[i + n * Int32(38)] = RF[i + n * Int32(38)]*xq1
        RF[i + n * Int32(39)] = RF[i + n * Int32(39)]*xq1
        RB[i + n * Int32(39)] = RB[i + n * Int32(39)]*xq4
        RF[i + n * Int32(40)] = RF[i + n * Int32(40)]*xq4
        RF[i + n * Int32(41)] = RF[i + n * Int32(41)]*xq4
        RF[i + n * Int32(42)] = RF[i + n * Int32(42)]*xq4
        RF[i + n * Int32(43)] = RF[i + n * Int32(43)]*xq4
        RF[i + n * Int32(44)] = RF[i + n * Int32(44)]*xq4
        RF[i + n * Int32(45)] = RF[i + n * Int32(45)]*xq4
        RF[i + n * Int32(46)] = RF[i + n * Int32(46)]*xq4
        RF[i + n * Int32(47)] = RF[i + n * Int32(47)]*xq2
        RF[i + n * Int32(48)] = RF[i + n * Int32(48)]*xq2
        RF[i + n * Int32(49)] = RF[i + n * Int32(49)]*xq2
        RB[i + n * Int32(49)] = RB[i + n * Int32(49)]*xq4
        RF[i + n * Int32(50)] = RF[i + n * Int32(50)]*xq2
        RB[i + n * Int32(50)] = RB[i + n * Int32(50)]*xq4
        RF[i + n * Int32(51)] = RF[i + n * Int32(51)]*xq2
        RF[i + n * Int32(52)] = RF[i + n * Int32(52)]*xq2
        RF[i + n * Int32(53)] = RF[i + n * Int32(53)]*xq2
        RB[i + n * Int32(53)] = RB[i + n * Int32(53)]*xq1
        RF[i + n * Int32(54)] = RF[i + n * Int32(54)]*xq2
        RF[i + n * Int32(55)] = RF[i + n * Int32(55)]*xq2
        RF[i + n * Int32(58)] = RF[i + n * Int32(58)]*xq3
        RB[i + n * Int32(58)] = RB[i + n * Int32(58)]*xq2
        RF[i + n * Int32(59)] = RF[i + n * Int32(59)]*xq3
        RB[i + n * Int32(59)] = RB[i + n * Int32(59)]*xq1
        RF[i + n * Int32(60)] = RF[i + n * Int32(60)]*xq3
        RF[i + n * Int32(61)] = RF[i + n * Int32(61)]*xq3
        RB[i + n * Int32(61)] = RB[i + n * Int32(61)]*xq4
        RF[i + n * Int32(62)] = RF[i + n * Int32(62)]*xq3
        RF[i + n * Int32(63)] = RF[i + n * Int32(63)]*xq3
        RF[i + n * Int32(64)] = RF[i + n * Int32(64)]*xq3
        RF[i + n * Int32(65)] = RF[i + n * Int32(65)]*xq3
        RF[i + n * Int32(66)] = RF[i + n * Int32(66)]*xq3
        RB[i + n * Int32(66)] = RB[i + n * Int32(66)]*xq2
        RF[i + n * Int32(67)] = RF[i + n * Int32(67)]*xq3
        RB[i + n * Int32(67)] = RB[i + n * Int32(67)]*xq2
        RF[i + n * Int32(68)] = RF[i + n * Int32(68)]*xq3
        RB[i + n * Int32(68)] = RB[i + n * Int32(68)]*xq2
        RF[i + n * Int32(69)] = RF[i + n * Int32(69)]*xq3
        RB[i + n * Int32(70)] = RB[i + n * Int32(70)]*xq5
        RB[i + n * Int32(71)] = RB[i + n * Int32(71)]*xq4
        RB[i + n * Int32(72)] = RB[i + n * Int32(72)]*xq4
        RB[i + n * Int32(73)] = RB[i + n * Int32(73)]*xq4
        RB[i + n * Int32(74)] = RB[i + n * Int32(74)]*xq4
        RB[i + n * Int32(75)] = RB[i + n * Int32(75)]*xq4
        RF[i + n * Int32(76)] = RF[i + n * Int32(76)]*xq1
        RB[i + n * Int32(79)] = RB[i + n * Int32(79)]*xq2
        RB[i + n * Int32(80)] = RB[i + n * Int32(80)]*xq3
        RB[i + n * Int32(81)] = RB[i + n * Int32(81)]*xq5
        RB[i + n * Int32(84)] = RB[i + n * Int32(84)]*xq5
        RF[i + n * Int32(86)] = RF[i + n * Int32(86)]*xq1
        RB[i + n * Int32(86)] = RB[i + n * Int32(86)]*xq7
        RF[i + n * Int32(87)] = RF[i + n * Int32(87)]*xq4
        RF[i + n * Int32(88)] = RF[i + n * Int32(88)]*xq4
        RB[i + n * Int32(89)] = RB[i + n * Int32(89)]*xq4
        RF[i + n * Int32(90)] = RF[i + n * Int32(90)]*xq2
        RF[i + n * Int32(91)] = RF[i + n * Int32(91)]*xq3
        RB[i + n * Int32(93)] = RB[i + n * Int32(93)]*xq8
        RF[i + n * Int32(95)] = RF[i + n * Int32(95)]*xq5
        RF[i + n * Int32(96)] = RF[i + n * Int32(96)]*xq5
        RF[i + n * Int32(97)] = RF[i + n * Int32(97)]*xq5
        RB[i + n * Int32(97)] = RB[i + n * Int32(97)]*xq3
        RF[i + n * Int32(98)] = RF[i + n * Int32(98)]*xq5
        RF[i + n * Int32(99)] = RF[i + n * Int32(99)]*xq5
        RF[i + n * Int32(100)] = RF[i + n * Int32(100)]*xq5
        RF[i + n * Int32(104)] = RF[i + n * Int32(104)]*xq1
        RF[i + n * Int32(105)] = RF[i + n * Int32(105)]*xq2
        RF[i + n * Int32(106)] = RF[i + n * Int32(106)]*xq3
        RB[i + n * Int32(107)] = RB[i + n * Int32(107)]*xq3
        RF[i + n * Int32(110)] = RF[i + n * Int32(110)]*xq1
        RF[i + n * Int32(111)] = RF[i + n * Int32(111)]*xq2
        RB[i + n * Int32(111)] = RB[i + n * Int32(111)]*xq7
        RB[i + n * Int32(113)] = RB[i + n * Int32(113)]*xq6
        RF[i + n * Int32(114)] = RF[i + n * Int32(114)]*xq7
        RB[i + n * Int32(116)] = RB[i + n * Int32(116)]*xq2
        RF[i + n * Int32(119)] = RF[i + n * Int32(119)]*xq4
        RB[i + n * Int32(119)] = RB[i + n * Int32(119)]*xq7
        RF[i + n * Int32(121)] = RF[i + n * Int32(121)]*xq6
        RF[i + n * Int32(122)] = RF[i + n * Int32(122)]*xq6
        RB[i + n * Int32(122)] = RB[i + n * Int32(122)]*xq2
        RF[i + n * Int32(123)] = RF[i + n * Int32(123)]*xq6
        RF[i + n * Int32(124)] = RF[i + n * Int32(124)]*xq6
        RB[i + n * Int32(124)] = RB[i + n * Int32(124)]*xq2
        RB[i + n * Int32(125)] = RB[i + n * Int32(125)]*xq9
        RB[i + n * Int32(129)] = RB[i + n * Int32(129)]*xq2
        RF[i + n * Int32(131)] = RF[i + n * Int32(131)]*xq7
        RF[i + n * Int32(132)] = RF[i + n * Int32(132)]*xq7
        RF[i + n * Int32(133)] = RF[i + n * Int32(133)]*xq7
        RB[i + n * Int32(133)] = RB[i + n * Int32(133)]*xq6
        RF[i + n * Int32(134)] = RF[i + n * Int32(134)]*xq7
        RF[i + n * Int32(135)] = RF[i + n * Int32(135)]*xq7
        RF[i + n * Int32(136)] = RF[i + n * Int32(136)]*xq7
        RF[i + n * Int32(137)] = RF[i + n * Int32(137)]*xq7
        RF[i + n * Int32(138)] = RF[i + n * Int32(138)]*xq7
        RB[i + n * Int32(138)] = RB[i + n * Int32(138)]*xq9
        RF[i + n * Int32(139)] = RF[i + n * Int32(139)]*xq7
        RB[i + n * Int32(139)] = RB[i + n * Int32(139)]*xq4
        RF[i + n * Int32(140)] = RF[i + n * Int32(140)]*xq7
        RB[i + n * Int32(140)] = RB[i + n * Int32(140)]*xq9
        RF[i + n * Int32(141)] = RF[i + n * Int32(141)]*xq7
        RF[i + n * Int32(143)] = RF[i + n * Int32(143)]*xq7
        RF[i + n * Int32(144)] = RF[i + n * Int32(144)]*xq7
        RF[i + n * Int32(145)] = RF[i + n * Int32(145)]*xq7
        RF[i + n * Int32(146)] = RF[i + n * Int32(146)]*xq9
        RF[i + n * Int32(147)] = RF[i + n * Int32(147)]*xq9
        RF[i + n * Int32(148)] = RF[i + n * Int32(148)]*xq9
        RB[i + n * Int32(148)] = RB[i + n * Int32(148)]*xq4
        RF[i + n * Int32(149)] = RF[i + n * Int32(149)]*xq9
        RF[i + n * Int32(150)] = RF[i + n * Int32(150)]*xq9
        RF[i + n * Int32(151)] = RF[i + n * Int32(151)]*xq9
        RF[i + n * Int32(152)] = RF[i + n * Int32(152)]*xq9
        RF[i + n * Int32(153)] = RF[i + n * Int32(153)]*xq9
        RB[i + n * Int32(154)] = RB[i + n * Int32(154)]*xq6
        RB[i + n * Int32(155)] = RB[i + n * Int32(155)]*xq8
        RB[i + n * Int32(156)] = RB[i + n * Int32(156)]*xq7
        RB[i + n * Int32(157)] = RB[i + n * Int32(157)]*xq7
        RB[i + n * Int32(158)] = RB[i + n * Int32(158)]*xq4
        RB[i + n * Int32(159)] = RB[i + n * Int32(159)]*xq2
        RB[i + n * Int32(160)] = RB[i + n * Int32(160)]*xq7
        RB[i + n * Int32(161)] = RB[i + n * Int32(161)]*xq7
        RF[i + n * Int32(163)] = RF[i + n * Int32(163)]*xq4
        RB[i + n * Int32(163)] = RB[i + n * Int32(163)]*xq8
        RF[i + n * Int32(164)] = RF[i + n * Int32(164)]*xq2
        RF[i + n * Int32(165)] = RF[i + n * Int32(165)]*xq3
        RB[i + n * Int32(165)] = RB[i + n * Int32(165)]*xq6
        RF[i + n * Int32(166)] = RF[i + n * Int32(166)]*xq3
        RB[i + n * Int32(167)] = RB[i + n * Int32(167)]*xq7
        RB[i + n * Int32(168)] = RB[i + n * Int32(168)]*xq10
        RF[i + n * Int32(169)] = RF[i + n * Int32(169)]*xq8
        RF[i + n * Int32(170)] = RF[i + n * Int32(170)]*xq8
        RF[i + n * Int32(171)] = RF[i + n * Int32(171)]*xq8
        RF[i + n * Int32(172)] = RF[i + n * Int32(172)]*xq8
        RF[i + n * Int32(173)] = RF[i + n * Int32(173)]*xq8
        RF[i + n * Int32(174)] = RF[i + n * Int32(174)]*xq8
        RF[i + n * Int32(175)] = RF[i + n * Int32(175)]*xq8
        RF[i + n * Int32(176)] = RF[i + n * Int32(176)]*xq8
        RF[i + n * Int32(177)] = RF[i + n * Int32(177)]*xq8
        RB[i + n * Int32(179)] = RB[i + n * Int32(179)]*xq8
        RB[i + n * Int32(180)] = RB[i + n * Int32(180)]*xq8
        RB[i + n * Int32(181)] = RB[i + n * Int32(181)]*xq8
        RF[i + n * Int32(182)] = RF[i + n * Int32(182)]*xq3
        RB[i + n * Int32(182)] = RB[i + n * Int32(182)]*xq8
        RB[i + n * Int32(183)] = RB[i + n * Int32(183)]*xq8
        RB[i + n * Int32(185)] = RB[i + n * Int32(185)]*xq6
        RB[i + n * Int32(187)] = RB[i + n * Int32(187)]*xq7
        RF[i + n * Int32(188)] = RF[i + n * Int32(188)]*xq4
        RB[i + n * Int32(189)] = RB[i + n * Int32(189)]*xq10
        RF[i + n * Int32(198)] = RF[i + n * Int32(198)]*xq10
        RB[i + n * Int32(198)] = RB[i + n * Int32(198)]*xq8
        RF[i + n * Int32(199)] = RF[i + n * Int32(199)]*xq10
        RF[i + n * Int32(200)] = RF[i + n * Int32(200)]*xq10
        RB[i + n * Int32(200)] = RB[i + n * Int32(200)]*xq8
        RF[i + n * Int32(201)] = RF[i + n * Int32(201)]*xq10
        RF[i + n * Int32(202)] = RF[i + n * Int32(202)]*xq10
        RF[i + n * Int32(203)] = RF[i + n * Int32(203)]*xq10
        RB[i + n * Int32(203)] = RB[i + n * Int32(203)]*xq8
        RF[i + n * Int32(204)] = RF[i + n * Int32(204)]*xq10
    end
    return nothing
end

@inline function rdwdot_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        ROP5 = R((RF[i + n * Int32(4)] - RB[i + n * Int32(4)]) + (RF[i + n * Int32(5)] - RB[i + n * Int32(5)]) + (RF[i + n * Int32(6)] - RB[i + n * Int32(6)]) + (RF[i + n * Int32(7)] - RB[i + n * Int32(7)]))
        ROP12 = R((RF[i + n * Int32(11)] - RB[i + n * Int32(11)]) + (RF[i + n * Int32(12)] - RB[i + n * Int32(12)]) + (RF[i + n * Int32(13)] - RB[i + n * Int32(13)]) + (RF[i + n * Int32(14)] - RB[i + n * Int32(14)]))
        WDOT[i + n * Int32(1)] = (-(RF[i + n * Int32(0)] - RB[i + n * Int32(0)]) +(RF[i + n * Int32(1)] - RB[i + n * Int32(1)]) +(RF[i + n * Int32(2)] - RB[i + n * Int32(2)]) -ROP5 -ROP5 -(RF[i + n * Int32(8)] - RB[i + n * Int32(8)]) -(RF[i + n * Int32(9)] - RB[i + n * Int32(9)]) -ROP12 -(RF[i + n * Int32(16)] - RB[i + n * Int32(16)]) -(RF[i + n * Int32(17)] - RB[i + n * Int32(17)]) -(RF[i + n * Int32(18)] - RB[i + n * Int32(18)]) -(RF[i + n * Int32(23)] - RB[i + n * Int32(23)]) -(RF[i + n * Int32(24)] - RB[i + n * Int32(24)]) +(RF[i + n * Int32(29)] - RB[i + n * Int32(29)]) +(RF[i + n * Int32(33)] - RB[i + n * Int32(33)]) +(RF[i + n * Int32(34)] - RB[i + n * Int32(34)]) +(RF[i + n * Int32(35)] - RB[i + n * Int32(35)]) +(RF[i + n * Int32(36)] - RB[i + n * Int32(36)]) -(RF[i + n * Int32(40)] - RB[i + n * Int32(40)]) -(RF[i + n * Int32(41)] - RB[i + n * Int32(41)]) +(RF[i + n * Int32(43)] - RB[i + n * Int32(43)]) +(RF[i + n * Int32(45)] - RB[i + n * Int32(45)]) -(RF[i + n * Int32(47)] - RB[i + n * Int32(47)]) +(RF[i + n * Int32(48)] - RB[i + n * Int32(48)]) +(RF[i + n * Int32(49)] - RB[i + n * Int32(49)]) +(RF[i + n * Int32(51)] - RB[i + n * Int32(51)]) +(RF[i + n * Int32(51)] - RB[i + n * Int32(51)]) +(RF[i + n * Int32(52)] - RB[i + n * Int32(52)]) +(RF[i + n * Int32(56)] - RB[i + n * Int32(56)]) -(RF[i + n * Int32(59)] - RB[i + n * Int32(59)]) +(RF[i + n * Int32(61)] - RB[i + n * Int32(61)]) +(RF[i + n * Int32(62)] - RB[i + n * Int32(62)]) +(RF[i + n * Int32(63)] - RB[i + n * Int32(63)]) +(RF[i + n * Int32(64)] - RB[i + n * Int32(64)]) -(RF[i + n * Int32(70)] - RB[i + n * Int32(70)]) -(RF[i + n * Int32(71)] - RB[i + n * Int32(71)]) +(RF[i + n * Int32(76)] - RB[i + n * Int32(76)]) -(RF[i + n * Int32(77)] - RB[i + n * Int32(77)]) +(RF[i + n * Int32(78)] - RB[i + n * Int32(78)]) +(RF[i + n * Int32(86)] - RB[i + n * Int32(86)]) +(RF[i + n * Int32(90)] - RB[i + n * Int32(90)]) +(RF[i + n * Int32(91)] - RB[i + n * Int32(91)]) +(RF[i + n * Int32(93)] - RB[i + n * Int32(93)]) -(RF[i + n * Int32(95)] - RB[i + n * Int32(95)]) -(RF[i + n * Int32(96)] - RB[i + n * Int32(96)]) -(RF[i + n * Int32(97)] - RB[i + n * Int32(97)]) -(RF[i + n * Int32(101)] - RB[i + n * Int32(101)]) +(RF[i + n * Int32(104)] - RB[i + n * Int32(104)]) -(RF[i + n * Int32(107)] - RB[i + n * Int32(107)]) +(RF[i + n * Int32(108)] - RB[i + n * Int32(108)]) +(RF[i + n * Int32(114)] - RB[i + n * Int32(114)]) +(RF[i + n * Int32(115)] - RB[i + n * Int32(115)]) +(RF[i + n * Int32(117)] - RB[i + n * Int32(117)]) +(RF[i + n * Int32(123)] - RB[i + n * Int32(123)]) -(RF[i + n * Int32(125)] - RB[i + n * Int32(125)]) -(RF[i + n * Int32(126)] - RB[i + n * Int32(126)]) -(RF[i + n * Int32(127)] - RB[i + n * Int32(127)]) -(RF[i + n * Int32(131)] - RB[i + n * Int32(131)]) -(RF[i + n * Int32(132)] - RB[i + n * Int32(132)]) -(RF[i + n * Int32(133)] - RB[i + n * Int32(133)]) +(RF[i + n * Int32(134)] - RB[i + n * Int32(134)]) +(RF[i + n * Int32(145)] - RB[i + n * Int32(145)]) -(RF[i + n * Int32(147)] - RB[i + n * Int32(147)]) -(RF[i + n * Int32(148)] - RB[i + n * Int32(148)]) -(RF[i + n * Int32(149)] - RB[i + n * Int32(149)]) -(RF[i + n * Int32(155)] - RB[i + n * Int32(155)]) -(RF[i + n * Int32(156)] - RB[i + n * Int32(156)]) +(RF[i + n * Int32(164)] - RB[i + n * Int32(164)]) +(RF[i + n * Int32(166)] - RB[i + n * Int32(166)]) -(RF[i + n * Int32(169)] - RB[i + n * Int32(169)]) -(RF[i + n * Int32(170)] - RB[i + n * Int32(170)]) +(RF[i + n * Int32(172)] - RB[i + n * Int32(172)]) -(RF[i + n * Int32(179)] - RB[i + n * Int32(179)]) -(RF[i + n * Int32(184)] - RB[i + n * Int32(184)]) -(RF[i + n * Int32(185)] - RB[i + n * Int32(185)]) -(RF[i + n * Int32(189)] - RB[i + n * Int32(189)]) -(RF[i + n * Int32(190)] - RB[i + n * Int32(190)]) -(RF[i + n * Int32(191)] - RB[i + n * Int32(191)]) +(RF[i + n * Int32(192)] - RB[i + n * Int32(192)]) -(RF[i + n * Int32(198)] - RB[i + n * Int32(198)]) -(RF[i + n * Int32(199)] - RB[i + n * Int32(199)]))*rateconv *molwt[2]
    end
    return nothing
end

@inline function rdwdot2_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        WDOT[i + n * Int32(19)] = (+(RF[i + n * Int32(120)] - RB[i + n * Int32(120)]) +(RF[i + n * Int32(145)] - RB[i + n * Int32(145)]) +(RF[i + n * Int32(164)] - RB[i + n * Int32(164)]) +(RF[i + n * Int32(166)] - RB[i + n * Int32(166)]) -(RF[i + n * Int32(184)] - RB[i + n * Int32(184)]) -(RF[i + n * Int32(185)] - RB[i + n * Int32(185)]) -(RF[i + n * Int32(186)] - RB[i + n * Int32(186)]) -(RF[i + n * Int32(187)] - RB[i + n * Int32(187)]) -(RF[i + n * Int32(188)] - RB[i + n * Int32(188)]) +(RF[i + n * Int32(191)] - RB[i + n * Int32(191)]) +(RF[i + n * Int32(194)] - RB[i + n * Int32(194)]) +(RF[i + n * Int32(195)] - RB[i + n * Int32(195)]) +(RF[i + n * Int32(196)] - RB[i + n * Int32(196)]) +(RF[i + n * Int32(197)] - RB[i + n * Int32(197)]) +(RF[i + n * Int32(205)] - RB[i + n * Int32(205)]))*rateconv *molwt[20]
        WDOT[i + n * Int32(20)] = ((RF[i + n * Int32(144)] - RB[i + n * Int32(144)]) +(RF[i + n * Int32(184)] - RB[i + n * Int32(184)]) +(RF[i + n * Int32(186)] - RB[i + n * Int32(186)]) +(RF[i + n * Int32(188)] - RB[i + n * Int32(188)]) -(RF[i + n * Int32(189)] - RB[i + n * Int32(189)]) -(RF[i + n * Int32(190)] - RB[i + n * Int32(190)]) -(RF[i + n * Int32(191)] - RB[i + n * Int32(191)]) -(RF[i + n * Int32(192)] - RB[i + n * Int32(192)]) -(RF[i + n * Int32(193)] - RB[i + n * Int32(193)]) -(RF[i + n * Int32(194)] - RB[i + n * Int32(194)]) -(RF[i + n * Int32(195)] - RB[i + n * Int32(195)]) -(RF[i + n * Int32(196)] - RB[i + n * Int32(196)]) -(RF[i + n * Int32(197)] - RB[i + n * Int32(197)]) +(RF[i + n * Int32(199)] - RB[i + n * Int32(199)]) +(RF[i + n * Int32(201)] - RB[i + n * Int32(201)]) +(RF[i + n * Int32(202)] - RB[i + n * Int32(202)]) +(RF[i + n * Int32(204)] - RB[i + n * Int32(204)]))*rateconv *molwt[21]
        WDOT[i + n * Int32(21)] = 0.0
    end
    return nothing
end

@inline function rdwdot3_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        ROP114 = R((RF[i + n * Int32(113)] - RB[i + n * Int32(113)]) - (RF[i + n * Int32(121)] - RB[i + n * Int32(121)]))
        WDOT[i + n * Int32(12)] = (+(RF[i + n * Int32(30)] - RB[i + n * Int32(30)]) +(RF[i + n * Int32(36)] - RB[i + n * Int32(36)]) +(RF[i + n * Int32(40)] - RB[i + n * Int32(40)]) +(RF[i + n * Int32(52)] - RB[i + n * Int32(52)]) +(RF[i + n * Int32(54)] - RB[i + n * Int32(54)]) +(RF[i + n * Int32(62)] - RB[i + n * Int32(62)]) +(RF[i + n * Int32(69)] - RB[i + n * Int32(69)]) -(RF[i + n * Int32(70)] - RB[i + n * Int32(70)]) -(RF[i + n * Int32(71)] - RB[i + n * Int32(71)]) -(RF[i + n * Int32(72)] - RB[i + n * Int32(72)]) -(RF[i + n * Int32(73)] - RB[i + n * Int32(73)]) -(RF[i + n * Int32(74)] - RB[i + n * Int32(74)]) -(RF[i + n * Int32(75)] - RB[i + n * Int32(75)]) -(RF[i + n * Int32(76)] - RB[i + n * Int32(76)]) +(RF[i + n * Int32(78)] - RB[i + n * Int32(78)]) +(RF[i + n * Int32(82)] - RB[i + n * Int32(82)]) -(RF[i + n * Int32(89)] - RB[i + n * Int32(89)]) +(RF[i + n * Int32(95)] - RB[i + n * Int32(95)]) +(RF[i + n * Int32(98)] - RB[i + n * Int32(98)]) +(RF[i + n * Int32(99)] - RB[i + n * Int32(99)]) +(RF[i + n * Int32(100)] - RB[i + n * Int32(100)]) +(RF[i + n * Int32(139)] - RB[i + n * Int32(139)]) +(RF[i + n * Int32(153)] - RB[i + n * Int32(153)]) +(RF[i + n * Int32(159)] - RB[i + n * Int32(159)]) +(RF[i + n * Int32(171)] - RB[i + n * Int32(171)]) +(RF[i + n * Int32(176)] - RB[i + n * Int32(176)]) +(RF[i + n * Int32(187)] - RB[i + n * Int32(187)]) +(RF[i + n * Int32(200)] - RB[i + n * Int32(200)]) +(RF[i + n * Int32(203)] - RB[i + n * Int32(203)]))*rateconv *molwt[13]
        WDOT[i + n * Int32(13)] = (+(RF[i + n * Int32(56)] - RB[i + n * Int32(56)]) +(RF[i + n * Int32(57)] - RB[i + n * Int32(57)]) +(RF[i + n * Int32(110)] - RB[i + n * Int32(110)]) +(RF[i + n * Int32(112)] - RB[i + n * Int32(112)]) -ROP114 +(RF[i + n * Int32(114)] - RB[i + n * Int32(114)]) -(RF[i + n * Int32(115)] - RB[i + n * Int32(115)]) -(RF[i + n * Int32(116)] - RB[i + n * Int32(116)]) -(RF[i + n * Int32(117)] - RB[i + n * Int32(117)]) -(RF[i + n * Int32(118)] - RB[i + n * Int32(118)]) -(RF[i + n * Int32(119)] - RB[i + n * Int32(119)]) -(RF[i + n * Int32(120)] - RB[i + n * Int32(120)]) +(RF[i + n * Int32(132)] - RB[i + n * Int32(132)]) +(RF[i + n * Int32(136)] - RB[i + n * Int32(136)]) +(RF[i + n * Int32(137)] - RB[i + n * Int32(137)]) +(RF[i + n * Int32(143)] - RB[i + n * Int32(143)]))*rateconv *molwt[14]
        WDOT[i + n * Int32(14)] = (+(RF[i + n * Int32(90)] - RB[i + n * Int32(90)]) +(RF[i + n * Int32(91)] - RB[i + n * Int32(91)]) +(RF[i + n * Int32(94)] - RB[i + n * Int32(94)]) +(RF[i + n * Int32(104)] - RB[i + n * Int32(104)]) +(RF[i + n * Int32(131)] - RB[i + n * Int32(131)]) +(RF[i + n * Int32(141)] - RB[i + n * Int32(141)]) +(RF[i + n * Int32(142)] - RB[i + n * Int32(142)]) -(RF[i + n * Int32(154)] - RB[i + n * Int32(154)]) -(RF[i + n * Int32(155)] - RB[i + n * Int32(155)]) -(RF[i + n * Int32(156)] - RB[i + n * Int32(156)]) -(RF[i + n * Int32(157)] - RB[i + n * Int32(157)]) -(RF[i + n * Int32(158)] - RB[i + n * Int32(158)]) -(RF[i + n * Int32(159)] - RB[i + n * Int32(159)]) -(RF[i + n * Int32(160)] - RB[i + n * Int32(160)]) -(RF[i + n * Int32(161)] - RB[i + n * Int32(161)]) -(RF[i + n * Int32(162)] - RB[i + n * Int32(162)]) -(RF[i + n * Int32(163)] - RB[i + n * Int32(163)]) -(RF[i + n * Int32(164)] - RB[i + n * Int32(164)]) -(RF[i + n * Int32(165)] - RB[i + n * Int32(165)]) -(RF[i + n * Int32(166)] - RB[i + n * Int32(166)]) -(RF[i + n * Int32(167)] - RB[i + n * Int32(167)]) -(RF[i + n * Int32(168)] - RB[i + n * Int32(168)]) +(RF[i + n * Int32(170)] - RB[i + n * Int32(170)]) +(RF[i + n * Int32(173)] - RB[i + n * Int32(173)]) +(RF[i + n * Int32(175)] - RB[i + n * Int32(175)]) +(RF[i + n * Int32(190)] - RB[i + n * Int32(190)]))*rateconv *molwt[15]
        WDOT[i + n * Int32(15)] = (+(RF[i + n * Int32(92)] - RB[i + n * Int32(92)]) +(RF[i + n * Int32(169)] - RB[i + n * Int32(169)]) +(RF[i + n * Int32(174)] - RB[i + n * Int32(174)]) +(RF[i + n * Int32(177)] - RB[i + n * Int32(177)]) +(RF[i + n * Int32(178)] - RB[i + n * Int32(178)]) -(RF[i + n * Int32(179)] - RB[i + n * Int32(179)]) -(RF[i + n * Int32(180)] - RB[i + n * Int32(180)]) -(RF[i + n * Int32(181)] - RB[i + n * Int32(181)]) -(RF[i + n * Int32(182)] - RB[i + n * Int32(182)]) -(RF[i + n * Int32(183)] - RB[i + n * Int32(183)]))*rateconv *molwt[16]
        WDOT[i + n * Int32(16)] = (+(RF[i + n * Int32(38)] - RB[i + n * Int32(38)]) -(RF[i + n * Int32(94)] - RB[i + n * Int32(94)]) -(RF[i + n * Int32(107)] - RB[i + n * Int32(107)]) -(RF[i + n * Int32(108)] - RB[i + n * Int32(108)]) -(RF[i + n * Int32(109)] - RB[i + n * Int32(109)]) -(RF[i + n * Int32(110)] - RB[i + n * Int32(110)]) -(RF[i + n * Int32(111)] - RB[i + n * Int32(111)]) -(RF[i + n * Int32(112)] - RB[i + n * Int32(112)]) -(RF[i + n * Int32(112)] - RB[i + n * Int32(112)]) +(RF[i + n * Int32(115)] - RB[i + n * Int32(115)]) +(RF[i + n * Int32(126)] - RB[i + n * Int32(126)]) +(RF[i + n * Int32(128)] - RB[i + n * Int32(128)]) +(RF[i + n * Int32(130)] - RB[i + n * Int32(130)]))*rateconv *molwt[17]
        WDOT[i + n * Int32(17)] = (+(RF[i + n * Int32(55)] - RB[i + n * Int32(55)]) +(RF[i + n * Int32(76)] - RB[i + n * Int32(76)]) +(RF[i + n * Int32(117)] - RB[i + n * Int32(117)]) +(RF[i + n * Int32(123)] - RB[i + n * Int32(123)]) -(RF[i + n * Int32(125)] - RB[i + n * Int32(125)]) -(RF[i + n * Int32(126)] - RB[i + n * Int32(126)]) -(RF[i + n * Int32(127)] - RB[i + n * Int32(127)]) -(RF[i + n * Int32(128)] - RB[i + n * Int32(128)]) -(RF[i + n * Int32(129)] - RB[i + n * Int32(129)]) -(RF[i + n * Int32(130)] - RB[i + n * Int32(130)]) +(RF[i + n * Int32(134)] - RB[i + n * Int32(134)]) +(RF[i + n * Int32(149)] - RB[i + n * Int32(149)]) +(RF[i + n * Int32(150)] - RB[i + n * Int32(150)]) +(RF[i + n * Int32(151)] - RB[i + n * Int32(151)]) +(RF[i + n * Int32(152)] - RB[i + n * Int32(152)]) +(RF[i + n * Int32(192)] - RB[i + n * Int32(192)]))*rateconv *molwt[18]
        WDOT[i + n * Int32(18)] = (+(RF[i + n * Int32(88)] - RB[i + n * Int32(88)]) +(RF[i + n * Int32(147)] - RB[i + n * Int32(147)]) +(RF[i + n * Int32(162)] - RB[i + n * Int32(162)]) +(RF[i + n * Int32(172)] - RB[i + n * Int32(172)]))*rateconv *molwt[19]
    end
    return nothing
end

@inline function rdwdot6_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        WDOT[i + n * Int32(10)] = (-(RF[i + n * Int32(28)] - RB[i + n * Int32(28)]) -(RF[i + n * Int32(29)] - RB[i + n * Int32(29)]) -(RF[i + n * Int32(30)] - RB[i + n * Int32(30)]) -(RF[i + n * Int32(31)] - RB[i + n * Int32(31)]) -(RF[i + n * Int32(32)] - RB[i + n * Int32(32)]) +(RF[i + n * Int32(33)] - RB[i + n * Int32(33)]) -(RF[i + n * Int32(38)] - RB[i + n * Int32(38)]) +(RF[i + n * Int32(39)] - RB[i + n * Int32(39)]) +(RF[i + n * Int32(41)] - RB[i + n * Int32(41)]) +(RF[i + n * Int32(42)] - RB[i + n * Int32(42)]) +(RF[i + n * Int32(44)] - RB[i + n * Int32(44)]) +(RF[i + n * Int32(45)] - RB[i + n * Int32(45)]) +(RF[i + n * Int32(46)] - RB[i + n * Int32(46)]) -(RF[i + n * Int32(55)] - RB[i + n * Int32(55)]) +(RF[i + n * Int32(60)] - RB[i + n * Int32(60)]) +(RF[i + n * Int32(64)] - RB[i + n * Int32(64)]) +(RF[i + n * Int32(65)] - RB[i + n * Int32(65)]) +(RF[i + n * Int32(69)] - RB[i + n * Int32(69)]) +(RF[i + n * Int32(87)] - RB[i + n * Int32(87)]) +(RF[i + n * Int32(94)] - RB[i + n * Int32(94)]) +(RF[i + n * Int32(107)] - RB[i + n * Int32(107)]) +(RF[i + n * Int32(108)] - RB[i + n * Int32(108)]) +(RF[i + n * Int32(108)] - RB[i + n * Int32(108)]) +(RF[i + n * Int32(109)] - RB[i + n * Int32(109)]) +(RF[i + n * Int32(109)] - RB[i + n * Int32(109)]) +(RF[i + n * Int32(110)] - RB[i + n * Int32(110)]) +(RF[i + n * Int32(111)] - RB[i + n * Int32(111)]) +(RF[i + n * Int32(112)] - RB[i + n * Int32(112)]) +(RF[i + n * Int32(112)] - RB[i + n * Int32(112)]) +(RF[i + n * Int32(116)] - RB[i + n * Int32(116)]) +(RF[i + n * Int32(118)] - RB[i + n * Int32(118)]) +(RF[i + n * Int32(119)] - RB[i + n * Int32(119)]) +(RF[i + n * Int32(122)] - RB[i + n * Int32(122)]) +(RF[i + n * Int32(127)] - RB[i + n * Int32(127)]) +(RF[i + n * Int32(135)] - RB[i + n * Int32(135)]) +(RF[i + n * Int32(142)] - RB[i + n * Int32(142)]) +(RF[i + n * Int32(146)] - RB[i + n * Int32(146)]) +(RF[i + n * Int32(153)] - RB[i + n * Int32(153)]) +(RF[i + n * Int32(163)] - RB[i + n * Int32(163)]) +(RF[i + n * Int32(178)] - RB[i + n * Int32(178)]) +(RF[i + n * Int32(188)] - RB[i + n * Int32(188)]))*rateconv *molwt[11]
        WDOT[i + n * Int32(11)] = (+(RF[i + n * Int32(28)] - RB[i + n * Int32(28)]) +(RF[i + n * Int32(29)] - RB[i + n * Int32(29)]) +(RF[i + n * Int32(31)] - RB[i + n * Int32(31)]) +(RF[i + n * Int32(32)] - RB[i + n * Int32(32)]) -(RF[i + n * Int32(39)] - RB[i + n * Int32(39)]) +(RF[i + n * Int32(43)] - RB[i + n * Int32(43)]) +(RF[i + n * Int32(51)] - RB[i + n * Int32(51)]) -(RF[i + n * Int32(69)] - RB[i + n * Int32(69)]) +(RF[i + n * Int32(124)] - RB[i + n * Int32(124)]) +(RF[i + n * Int32(129)] - RB[i + n * Int32(129)]))*rateconv *molwt[12]
    end
    return nothing
end

@inline function rdwdot7_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        WDOT[i + n * Int32(8)] = (+(RF[i + n * Int32(47)] - RB[i + n * Int32(47)]) +(RF[i + n * Int32(48)] - RB[i + n * Int32(48)]) +(RF[i + n * Int32(63)] - RB[i + n * Int32(63)]) -(RF[i + n * Int32(77)] - RB[i + n * Int32(77)]) -(RF[i + n * Int32(78)] - RB[i + n * Int32(78)]) -(RF[i + n * Int32(79)] - RB[i + n * Int32(79)]) -(RF[i + n * Int32(80)] - RB[i + n * Int32(80)]) -(RF[i + n * Int32(81)] - RB[i + n * Int32(81)]) -(RF[i + n * Int32(82)] - RB[i + n * Int32(82)]) -(RF[i + n * Int32(83)] - RB[i + n * Int32(83)]) -(RF[i + n * Int32(84)] - RB[i + n * Int32(84)]) -(RF[i + n * Int32(85)] - RB[i + n * Int32(85)]) -(RF[i + n * Int32(86)] - RB[i + n * Int32(86)]) -(RF[i + n * Int32(87)] - RB[i + n * Int32(87)]) -(RF[i + n * Int32(88)] - RB[i + n * Int32(88)]) -(RF[i + n * Int32(89)] - RB[i + n * Int32(89)]) -(RF[i + n * Int32(90)] - RB[i + n * Int32(90)]) -(RF[i + n * Int32(91)] - RB[i + n * Int32(91)]) -(RF[i + n * Int32(92)] - RB[i + n * Int32(92)]) -(RF[i + n * Int32(92)] - RB[i + n * Int32(92)]) -(RF[i + n * Int32(93)] - RB[i + n * Int32(93)]) -(RF[i + n * Int32(93)] - RB[i + n * Int32(93)]) -(RF[i + n * Int32(94)] - RB[i + n * Int32(94)]) +(RF[i + n * Int32(96)] - RB[i + n * Int32(96)]) +(RF[i + n * Int32(101)] - RB[i + n * Int32(101)]) +(RF[i + n * Int32(102)] - RB[i + n * Int32(102)]) +(RF[i + n * Int32(103)] - RB[i + n * Int32(103)]) +(RF[i + n * Int32(105)] - RB[i + n * Int32(105)]) +(RF[i + n * Int32(105)] - RB[i + n * Int32(105)]) +(RF[i + n * Int32(106)] - RB[i + n * Int32(106)]) +(RF[i + n * Int32(106)] - RB[i + n * Int32(106)]) +(RF[i + n * Int32(118)] - RB[i + n * Int32(118)]) -(RF[i + n * Int32(120)] - RB[i + n * Int32(120)]) +(RF[i + n * Int32(127)] - RB[i + n * Int32(127)]) +(RF[i + n * Int32(135)] - RB[i + n * Int32(135)]) -(RF[i + n * Int32(143)] - RB[i + n * Int32(143)]) -(RF[i + n * Int32(144)] - RB[i + n * Int32(144)]) -(RF[i + n * Int32(145)] - RB[i + n * Int32(145)]) +(RF[i + n * Int32(146)] - RB[i + n * Int32(146)]) +(RF[i + n * Int32(148)] - RB[i + n * Int32(148)]) +(RF[i + n * Int32(158)] - RB[i + n * Int32(158)]) -(RF[i + n * Int32(167)] - RB[i + n * Int32(167)]) -(RF[i + n * Int32(168)] - RB[i + n * Int32(168)]) +(RF[i + n * Int32(171)] - RB[i + n * Int32(171)]) +(RF[i + n * Int32(176)] - RB[i + n * Int32(176)]) +(RF[i + n * Int32(182)] - RB[i + n * Int32(182)]) -(RF[i + n * Int32(183)] - RB[i + n * Int32(183)]) +(RF[i + n * Int32(190)] - RB[i + n * Int32(190)]) +(RF[i + n * Int32(192)] - RB[i + n * Int32(192)]) -(RF[i + n * Int32(197)] - RB[i + n * Int32(197)]) +(RF[i + n * Int32(198)] - RB[i + n * Int32(198)]) -(RF[i + n * Int32(204)] - RB[i + n * Int32(204)]) +(RF[i + n * Int32(205)] - RB[i + n * Int32(205)]))*rateconv *molwt[9]
        WDOT[i + n * Int32(9)] = (+(RF[i + n * Int32(77)] - RB[i + n * Int32(77)]) +(RF[i + n * Int32(83)] - RB[i + n * Int32(83)]) +(RF[i + n * Int32(85)] - RB[i + n * Int32(85)]) +(RF[i + n * Int32(87)] - RB[i + n * Int32(87)]) +(RF[i + n * Int32(89)] - RB[i + n * Int32(89)]) -(RF[i + n * Int32(101)] - RB[i + n * Int32(101)]) -(RF[i + n * Int32(102)] - RB[i + n * Int32(102)]) -(RF[i + n * Int32(103)] - RB[i + n * Int32(103)]) -(RF[i + n * Int32(104)] - RB[i + n * Int32(104)]) -(RF[i + n * Int32(105)] - RB[i + n * Int32(105)]) -(RF[i + n * Int32(106)] - RB[i + n * Int32(106)]) +(RF[i + n * Int32(143)] - RB[i + n * Int32(143)]) +(RF[i + n * Int32(165)] - RB[i + n * Int32(165)]) +(RF[i + n * Int32(167)] - RB[i + n * Int32(167)]) +(RF[i + n * Int32(183)] - RB[i + n * Int32(183)]) +(RF[i + n * Int32(185)] - RB[i + n * Int32(185)]) +(RF[i + n * Int32(197)] - RB[i + n * Int32(197)]) +(RF[i + n * Int32(204)] - RB[i + n * Int32(204)]))*rateconv *molwt[10]
    end
    return nothing
end

@inline function rdwdot8_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        ROP12 = R((RF[i + n * Int32(11)] - RB[i + n * Int32(11)]) + (RF[i + n * Int32(12)] - RB[i + n * Int32(12)]) + (RF[i + n * Int32(13)] - RB[i + n * Int32(13)])+ (RF[i + n * Int32(14)] - RB[i + n * Int32(14)]))
        ROP22 = R((RF[i + n * Int32(21)] - RB[i + n * Int32(21)]) + (RF[i + n * Int32(22)] - RB[i + n * Int32(22)]))
        ROP27 = R((RF[i + n * Int32(26)] - RB[i + n * Int32(26)]) + (RF[i + n * Int32(27)] - RB[i + n * Int32(27)]))
        WDOT[i + n * Int32(6)] = (+ROP12 -(RF[i + n * Int32(16)] - RB[i + n * Int32(16)]) -(RF[i + n * Int32(17)] - RB[i + n * Int32(17)]) -(RF[i + n * Int32(18)] - RB[i + n * Int32(18)]) -(RF[i + n * Int32(19)] - RB[i + n * Int32(19)]) -(RF[i + n * Int32(20)] - RB[i + n * Int32(20)]) -ROP22 -ROP22 +(RF[i + n * Int32(23)] - RB[i + n * Int32(23)]) +(RF[i + n * Int32(25)] - RB[i + n * Int32(25)]) +ROP27 -(RF[i + n * Int32(32)] - RB[i + n * Int32(32)]) +(RF[i + n * Int32(46)] - RB[i + n * Int32(46)]) -(RF[i + n * Int32(54)] - RB[i + n * Int32(54)]) +(RF[i + n * Int32(74)] - RB[i + n * Int32(74)]) -(RF[i + n * Int32(75)] - RB[i + n * Int32(75)]) -(RF[i + n * Int32(83)] - RB[i + n * Int32(83)]) -(RF[i + n * Int32(84)] - RB[i + n * Int32(84)]) +(RF[i + n * Int32(85)] - RB[i + n * Int32(85)]) +(RF[i + n * Int32(100)] - RB[i + n * Int32(100)]) +(RF[i + n * Int32(137)] - RB[i + n * Int32(137)]) -(RF[i + n * Int32(140)] - RB[i + n * Int32(140)]) +(RF[i + n * Int32(141)] - RB[i + n * Int32(141)]) +(RF[i + n * Int32(152)] - RB[i + n * Int32(152)]) +(RF[i + n * Int32(161)] - RB[i + n * Int32(161)]) -(RF[i + n * Int32(162)] - RB[i + n * Int32(162)]) +(RF[i + n * Int32(173)] - RB[i + n * Int32(173)]) -(RF[i + n * Int32(174)] - RB[i + n * Int32(174)]) -(RF[i + n * Int32(175)] - RB[i + n * Int32(175)]) -(RF[i + n * Int32(176)] - RB[i + n * Int32(176)]) +(RF[i + n * Int32(177)] - RB[i + n * Int32(177)]) -(RF[i + n * Int32(186)] - RB[i + n * Int32(186)]) -(RF[i + n * Int32(187)] - RB[i + n * Int32(187)]) -(RF[i + n * Int32(196)] - RB[i + n * Int32(196)]) +(RF[i + n * Int32(202)] - RB[i + n * Int32(202)]) -(RF[i + n * Int32(203)] - RB[i + n * Int32(203)]))*rateconv *molwt[7]
        WDOT[i + n * Int32(7)] = (+(RF[i + n * Int32(15)] - RB[i + n * Int32(15)]) +ROP22 -(RF[i + n * Int32(23)] - RB[i + n * Int32(23)]) -(RF[i + n * Int32(24)] - RB[i + n * Int32(24)]) -(RF[i + n * Int32(25)] - RB[i + n * Int32(25)]) -ROP27 +(RF[i + n * Int32(75)] - RB[i + n * Int32(75)]) -(RF[i + n * Int32(85)] - RB[i + n * Int32(85)]) -(RF[i + n * Int32(141)] - RB[i + n * Int32(141)]) +(RF[i + n * Int32(175)] - RB[i + n * Int32(175)]) -(RF[i + n * Int32(177)] - RB[i + n * Int32(177)]) +(RF[i + n * Int32(196)] - RB[i + n * Int32(196)]))*rateconv *molwt[8]
    end
    return nothing
end

@inline function rdwdot9_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        ROP27 = R((RF[i + n * Int32(26)] - RB[i + n * Int32(26)]) + (RF[i + n * Int32(27)] - RB[i + n * Int32(27)]))
        WDOT[i + n * Int32(4)] = (+(RF[i + n * Int32(0)] - RB[i + n * Int32(0)]) +(RF[i + n * Int32(1)] - RB[i + n * Int32(1)]) -(RF[i + n * Int32(2)] - RB[i + n * Int32(2)]) -(RF[i + n * Int32(3)] - RB[i + n * Int32(3)]) -(RF[i + n * Int32(3)] - RB[i + n * Int32(3)]) -(RF[i + n * Int32(8)] - RB[i + n * Int32(8)]) +(RF[i + n * Int32(9)] - RB[i + n * Int32(9)]) -(RF[i + n * Int32(15)] - RB[i + n * Int32(15)]) -(RF[i + n * Int32(15)] - RB[i + n * Int32(15)]) +(RF[i + n * Int32(18)] - RB[i + n * Int32(18)]) +(RF[i + n * Int32(18)] - RB[i + n * Int32(18)]) +(RF[i + n * Int32(19)] - RB[i + n * Int32(19)]) -(RF[i + n * Int32(20)] - RB[i + n * Int32(20)]) +(RF[i + n * Int32(24)] - RB[i + n * Int32(24)]) +(RF[i + n * Int32(25)] - RB[i + n * Int32(25)]) -ROP27 -(RF[i + n * Int32(29)] - RB[i + n * Int32(29)]) +(RF[i + n * Int32(32)] - RB[i + n * Int32(32)]) -(RF[i + n * Int32(34)] - RB[i + n * Int32(34)]) +(RF[i + n * Int32(42)] - RB[i + n * Int32(42)]) -(RF[i + n * Int32(44)] - RB[i + n * Int32(44)]) +(RF[i + n * Int32(50)] - RB[i + n * Int32(50)]) -(RF[i + n * Int32(52)] - RB[i + n * Int32(52)]) -(RF[i + n * Int32(53)] - RB[i + n * Int32(53)]) +(RF[i + n * Int32(54)] - RB[i + n * Int32(54)]) -(RF[i + n * Int32(62)] - RB[i + n * Int32(62)]) +(RF[i + n * Int32(64)] - RB[i + n * Int32(64)]) +(RF[i + n * Int32(72)] - RB[i + n * Int32(72)]) -(RF[i + n * Int32(73)] - RB[i + n * Int32(73)]) -(RF[i + n * Int32(79)] - RB[i + n * Int32(79)]) -(RF[i + n * Int32(80)] - RB[i + n * Int32(80)]) +(RF[i + n * Int32(82)] - RB[i + n * Int32(82)]) +(RF[i + n * Int32(84)] - RB[i + n * Int32(84)]) +(RF[i + n * Int32(96)] - RB[i + n * Int32(96)]) +(RF[i + n * Int32(98)] - RB[i + n * Int32(98)]) -(RF[i + n * Int32(99)] - RB[i + n * Int32(99)]) +(RF[i + n * Int32(102)] - RB[i + n * Int32(102)]) -(RF[i + n * Int32(103)] - RB[i + n * Int32(103)]) +(RF[i + n * Int32(109)] - RB[i + n * Int32(109)]) -(RF[i + n * Int32(117)] - RB[i + n * Int32(117)]) -(RF[i + n * Int32(118)] - RB[i + n * Int32(118)]) -(RF[i + n * Int32(123)] - RB[i + n * Int32(123)]) +(RF[i + n * Int32(128)] - RB[i + n * Int32(128)]) -(RF[i + n * Int32(130)] - RB[i + n * Int32(130)]) -(RF[i + n * Int32(136)] - RB[i + n * Int32(136)]) +(RF[i + n * Int32(140)] - RB[i + n * Int32(140)]) +(RF[i + n * Int32(150)] - RB[i + n * Int32(150)]) -(RF[i + n * Int32(151)] - RB[i + n * Int32(151)]) +(RF[i + n * Int32(153)] - RB[i + n * Int32(153)]) +(RF[i + n * Int32(157)] - RB[i + n * Int32(157)]) -(RF[i + n * Int32(160)] - RB[i + n * Int32(160)]) +(RF[i + n * Int32(162)] - RB[i + n * Int32(162)]) +(RF[i + n * Int32(176)] - RB[i + n * Int32(176)]) +(RF[i + n * Int32(180)] - RB[i + n * Int32(180)]) -(RF[i + n * Int32(181)] - RB[i + n * Int32(181)]) +(RF[i + n * Int32(187)] - RB[i + n * Int32(187)]) +(RF[i + n * Int32(194)] - RB[i + n * Int32(194)]) -(RF[i + n * Int32(195)] - RB[i + n * Int32(195)]) -(RF[i + n * Int32(201)] - RB[i + n * Int32(201)]) +(RF[i + n * Int32(203)] - RB[i + n * Int32(203)]))*rateconv *molwt[5]
    end
    return nothing
end

@inline function rdwdot10_kernel(i, n::Int32, T::AbstractVector{R}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,
                              tconv::R, pconv::R, rateconv::R) where {R}
    i = i % Int32
    @inbounds begin
        ROP12 = R((RF[i + n * Int32(11)] - RB[i + n * Int32(11)]) + (RF[i + n * Int32(12)] - RB[i + n * Int32(12)]) + (RF[i + n * Int32(13)] - RB[i + n * Int32(13)])+ (RF[i + n * Int32(14)] - RB[i + n * Int32(14)]))
        ROP22 = R((RF[i + n * Int32(21)] - RB[i + n * Int32(21)]) + (RF[i + n * Int32(22)] - RB[i + n * Int32(22)]))
        ROP27 = R((RF[i + n * Int32(26)] - RB[i + n * Int32(26)]) + (RF[i + n * Int32(27)] - RB[i + n * Int32(27)]))
        ROP5 = R((RF[i + n * Int32(4)] - RB[i + n * Int32(4)]) + (RF[i + n * Int32(5)] - RB[i + n * Int32(5)]) + (RF[i + n * Int32(6)] - RB[i + n * Int32(6)]) + (RF[i + n * Int32(7)] - RB[i + n * Int32(7)]))
        WDOT[i + n * Int32(0)] = (-(RF[i + n * Int32(1)] - RB[i + n * Int32(1)]) -(RF[i + n * Int32(2)] - RB[i + n * Int32(2)]) +ROP5 +(RF[i + n * Int32(17)] - RB[i + n * Int32(17)]) +(RF[i + n * Int32(23)] - RB[i + n * Int32(23)]) -(RF[i + n * Int32(30)] - RB[i + n * Int32(30)]) -(RF[i + n * Int32(35)] - RB[i + n * Int32(35)]) +(RF[i + n * Int32(41)] - RB[i + n * Int32(41)]) -(RF[i + n * Int32(48)] - RB[i + n * Int32(48)]) +(RF[i + n * Int32(57)] - RB[i + n * Int32(57)]) +(RF[i + n * Int32(59)] - RB[i + n * Int32(59)]) +(RF[i + n * Int32(60)] - RB[i + n * Int32(60)]) -(RF[i + n * Int32(63)] - RB[i + n * Int32(63)]) +(RF[i + n * Int32(71)] - RB[i + n * Int32(71)]) +(RF[i + n * Int32(95)] - RB[i + n * Int32(95)]) +(RF[i + n * Int32(101)] - RB[i + n * Int32(101)]) +(RF[i + n * Int32(126)] - RB[i + n * Int32(126)]) +(RF[i + n * Int32(132)] - RB[i + n * Int32(132)]) +(RF[i + n * Int32(133)] - RB[i + n * Int32(133)]) +(RF[i + n * Int32(149)] - RB[i + n * Int32(149)]) +(RF[i + n * Int32(154)] - RB[i + n * Int32(154)]) +(RF[i + n * Int32(156)] - RB[i + n * Int32(156)]) +(RF[i + n * Int32(170)] - RB[i + n * Int32(170)]) +(RF[i + n * Int32(179)] - RB[i + n * Int32(179)]) +(RF[i + n * Int32(191)] - RB[i + n * Int32(191)]) +(RF[i + n * Int32(199)] - RB[i + n * Int32(199)]))*rateconv*molwt[1]
        WDOT[i + n * Int32(2)] = (+(RF[i + n * Int32(0)] - RB[i + n * Int32(0)]) -(RF[i + n * Int32(1)] - RB[i + n * Int32(1)]) +(RF[i + n * Int32(3)] - RB[i + n * Int32(3)]) -(RF[i + n * Int32(9)] - RB[i + n * Int32(9)]) -(RF[i + n * Int32(10)] - RB[i + n * Int32(10)]) -(RF[i + n * Int32(10)] - RB[i + n * Int32(10)]) +(RF[i + n * Int32(16)] - RB[i + n * Int32(16)]) -(RF[i + n * Int32(19)] - RB[i + n * Int32(19)]) -(RF[i + n * Int32(25)] - RB[i + n * Int32(25)]) -(RF[i + n * Int32(28)] - RB[i + n * Int32(28)]) +(RF[i + n * Int32(31)] - RB[i + n * Int32(31)]) -(RF[i + n * Int32(33)] - RB[i + n * Int32(33)]) +(RF[i + n * Int32(37)] - RB[i + n * Int32(37)]) -(RF[i + n * Int32(42)] - RB[i + n * Int32(42)]) -(RF[i + n * Int32(43)] - RB[i + n * Int32(43)]) -(RF[i + n * Int32(49)] - RB[i + n * Int32(49)]) -(RF[i + n * Int32(60)] - RB[i + n * Int32(60)]) -(RF[i + n * Int32(61)] - RB[i + n * Int32(61)]) -(RF[i + n * Int32(72)] - RB[i + n * Int32(72)]) -(RF[i + n * Int32(78)] - RB[i + n * Int32(78)]) +(RF[i + n * Int32(81)] - RB[i + n * Int32(81)]) -(RF[i + n * Int32(98)] - RB[i + n * Int32(98)]) -(RF[i + n * Int32(102)] - RB[i + n * Int32(102)]) -(RF[i + n * Int32(108)] - RB[i + n * Int32(108)]) -(RF[i + n * Int32(115)] - RB[i + n * Int32(115)]) -(RF[i + n * Int32(116)] - RB[i + n * Int32(116)]) -(RF[i + n * Int32(122)] - RB[i + n * Int32(122)]) -(RF[i + n * Int32(128)] - RB[i + n * Int32(128)]) -(RF[i + n * Int32(129)] - RB[i + n * Int32(129)]) -(RF[i + n * Int32(134)] - RB[i + n * Int32(134)]) -(RF[i + n * Int32(135)] - RB[i + n * Int32(135)]) +(RF[i + n * Int32(138)] - RB[i + n * Int32(138)]) -(RF[i + n * Int32(150)] - RB[i + n * Int32(150)]) -(RF[i + n * Int32(157)] - RB[i + n * Int32(157)]) -(RF[i + n * Int32(158)] - RB[i + n * Int32(158)]) -(RF[i + n * Int32(159)] - RB[i + n * Int32(159)]) -(RF[i + n * Int32(171)] - RB[i + n * Int32(171)]) -(RF[i + n * Int32(172)] - RB[i + n * Int32(172)]) -(RF[i + n * Int32(180)] - RB[i + n * Int32(180)]) -(RF[i + n * Int32(192)] - RB[i + n * Int32(192)]) -(RF[i + n * Int32(193)] - RB[i + n * Int32(193)]) -(RF[i + n * Int32(194)] - RB[i + n * Int32(194)]) -(RF[i + n * Int32(200)] - RB[i + n * Int32(200)]))*rateconv *molwt[3]
        WDOT[i + n * Int32(3)] = (-(RF[i + n * Int32(0)] - RB[i + n * Int32(0)]) +(RF[i + n * Int32(10)] - RB[i + n * Int32(10)]) -ROP12 +(RF[i + n * Int32(17)] - RB[i + n * Int32(17)]) +(RF[i + n * Int32(19)] - RB[i + n * Int32(19)]) +(RF[i + n * Int32(20)] - RB[i + n * Int32(20)]) +ROP22 -(RF[i + n * Int32(31)] - RB[i + n * Int32(31)]) -(RF[i + n * Int32(37)] - RB[i + n * Int32(37)]) -(RF[i + n * Int32(46)] - RB[i + n * Int32(46)]) -(RF[i + n * Int32(50)] - RB[i + n * Int32(50)]) -(RF[i + n * Int32(51)] - RB[i + n * Int32(51)]) -(RF[i + n * Int32(64)] - RB[i + n * Int32(64)]) -(RF[i + n * Int32(65)] - RB[i + n * Int32(65)]) -(RF[i + n * Int32(74)] - RB[i + n * Int32(74)]) -(RF[i + n * Int32(81)] - RB[i + n * Int32(81)]) -(RF[i + n * Int32(82)] - RB[i + n * Int32(82)]) +(RF[i + n * Int32(83)] - RB[i + n * Int32(83)]) -(RF[i + n * Int32(100)] - RB[i + n * Int32(100)]) -(RF[i + n * Int32(109)] - RB[i + n * Int32(109)]) -(RF[i + n * Int32(124)] - RB[i + n * Int32(124)]) -(RF[i + n * Int32(137)] - RB[i + n * Int32(137)]) -(RF[i + n * Int32(138)] - RB[i + n * Int32(138)]) -(RF[i + n * Int32(139)] - RB[i + n * Int32(139)]) -(RF[i + n * Int32(152)] - RB[i + n * Int32(152)]) -(RF[i + n * Int32(153)] - RB[i + n * Int32(153)]) -(RF[i + n * Int32(161)] - RB[i + n * Int32(161)]) -(RF[i + n * Int32(173)] - RB[i + n * Int32(173)]) +(RF[i + n * Int32(174)] - RB[i + n * Int32(174)]) +(RF[i + n * Int32(186)] - RB[i + n * Int32(186)]) -(RF[i + n * Int32(202)] - RB[i + n * Int32(202)]))*rateconv *molwt[4]
        WDOT[i + n * Int32(5)] = (+(RF[i + n * Int32(2)] - RB[i + n * Int32(2)]) +(RF[i + n * Int32(3)] - RB[i + n * Int32(3)]) +(RF[i + n * Int32(8)] - RB[i + n * Int32(8)]) +(RF[i + n * Int32(16)] - RB[i + n * Int32(16)]) +(RF[i + n * Int32(20)] - RB[i + n * Int32(20)]) +(RF[i + n * Int32(24)] - RB[i + n * Int32(24)]) +ROP27 -(RF[i + n * Int32(36)] - RB[i + n * Int32(36)]) +(RF[i + n * Int32(44)] - RB[i + n * Int32(44)]) +(RF[i + n * Int32(53)] - RB[i + n * Int32(53)]) +(RF[i + n * Int32(65)] - RB[i + n * Int32(65)]) +(RF[i + n * Int32(73)] - RB[i + n * Int32(73)]) +(RF[i + n * Int32(79)] - RB[i + n * Int32(79)]) +(RF[i + n * Int32(80)] - RB[i + n * Int32(80)]) +(RF[i + n * Int32(97)] - RB[i + n * Int32(97)]) +(RF[i + n * Int32(99)] - RB[i + n * Int32(99)]) +(RF[i + n * Int32(103)] - RB[i + n * Int32(103)]) +(RF[i + n * Int32(130)] - RB[i + n * Int32(130)]) +(RF[i + n * Int32(136)] - RB[i + n * Int32(136)]) +(RF[i + n * Int32(151)] - RB[i + n * Int32(151)]) +(RF[i + n * Int32(160)] - RB[i + n * Int32(160)]) +(RF[i + n * Int32(181)] - RB[i + n * Int32(181)]) +(RF[i + n * Int32(195)] - RB[i + n * Int32(195)]) +(RF[i + n * Int32(201)] - RB[i + n * Int32(201)]))*rateconv *molwt[6]
    end
    return nothing
end
