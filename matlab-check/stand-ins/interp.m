function y = interp(x, r)
% Stands in for interp from the Signal Processing Toolbox, which the original uses only to smooth
% the colours of plots. No result depends on it.
    n = numel(x);
    y = interp1(1:n, x(:), min(1 + (0:n * r - 1)' / r, n));
end
