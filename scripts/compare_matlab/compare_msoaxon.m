function compare_msoaxon(part, outfile, codedir, round)
% COMPARE_MSOAXON  One part of the msoaxon / MATLAB comparison (issue #329).
%
%   compare_msoaxon('results'|'accuracy'|'speed', 'out.json', '/path/to/2020/files', 1)
%
% Calls the 2020 files in codedir UNCHANGED (msoAxon, TwoCpt, BinarySearch,
% Synaptic) and writes what they return to one JSON file. Only the accuracy
% part's tight-tolerance reference runs a scratch copy whose tolerance is
% edited, and it says so in the file. Inputs come from cases.json, shared with
% compare_python.py. Each part is run alone, so a failure loses only that part.
if nargin < 4, round = 1; end
warning('off', 'all');
here = fileparts(mfilename('fullpath'));
C = jsondecode(fileread(fullfile(here, 'cases.json')));
addpath(codedir);
tstart = tic;
S = struct('part', part, 'round', round, 'matlab', version('-release'), ...
    'computer', computer(), 'cpu', shell('grep -m1 "model name" /proc/cpuinfo | cut -d: -f2'), ...
    'cores', maxNumCompThreads, 'date', datestr(now, 'yyyy-mm-dd'));
switch part
    case 'results', S = part_results(S, C);
    case 'accuracy', S = part_accuracy(S, C, codedir);
    case 'speed', S = part_speed(S, C);
    otherwise, error('unknown part %s', part);
end
S.peak_rss_mb = rss_mb();
S.part_seconds = toc(tstart);
fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(S)); fclose(fid);
fprintf('%s done in %.1f s -> %s\n', part, S.part_seconds, outfile);
end

function S = part_results(S, C)
Syn.Exists = false; Syn.Diff = 1;
for k = 1:numel(C.runs)
    c = C.runs(k);
    [t, y] = msoAxon(c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn);
    [t2, x] = TwoCpt(c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn);
    S.traces(k) = struct('multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, c.node)), ...
        'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
    fprintf('trace %d/%d\n', k, numel(C.runs));
end
A = load('Area'); S.gkht_two = 0.1 / A.SA(1) * 1000;  % TwoCpt.m's own KHT [nS]
% resting potential and drift, no input
[t, y] = msoAxon('step', 5, 15, 0, 3, 'active-full', C.rest_t_end, C.v0, 1, Syn);
[t2, x] = TwoCpt('step', 5, 15, 0, 3, 'active-full', C.rest_t_end, C.v0, 1, Syn);
S.rest = struct('multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, 3)), ...
    'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
% rheobase: BinarySearch's step search, one point (a 10 ms step, rounded to 10 pA)
[S.rheobase.multi, S.rheobase.two] = BinarySearch('step', 1, 3, C.factor, 15000);
% model runs per threshold, from the profiler (the files cannot be edited to count)
profile('on'); BinarySearch('EPSGpair', C.sweep_small, 3, C.factor, C.sweep_max); profile('off');
ft = profile('info').FunctionTable;
S.runs.points = C.sweep_small;
S.runs.multi = sum([ft(strcmp({ft.FunctionName}, 'msoAxon')).NumCalls]);
S.runs.two = sum([ft(strcmp({ft.FunctionName}, 'TwoCpt')).NumCalls]);
% Synaptic.m: its noise is MATLAB's own generator, so save it for the Python side
Sy = struct('Exists', true, 'Diff', 1, 'tEnd', C.t_end, 'freq', C.synaptic.freq, ...
    'gE', C.synaptic.gE, 'VsynE', C.synaptic.VsynE, 'randomIn', C.synaptic.randomIn);
[tS, gS] = Synaptic(Sy);
[t, y] = msoAxon('Synaptic', 5, 15, 0, C.synaptic.node, 'active-full', C.t_end, C.v0, 1, Sy);
[t2, x] = TwoCpt('Synaptic', 5, 15, 0, C.synaptic.node, 'active-full', C.t_end, C.v0, 1, Sy);
S.synaptic = struct('noise_t', tS, 'noise_g', gS, ...
    'multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, C.synaptic.node)), ...
    'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
end

function S = part_accuracy(S, C, codedir)
% The reference is a scratch copy of the files with ode15s's tolerance edited.
tmp = tempname; mkdir(tmp);
for f = {'msoAxon.m', 'TwoCpt.m', 'TwoCptODE.m', 'Synaptic.m', 'Area.mat', 'Coupling.mat', 'Fractions.mat', 'Constants.m'}
    copyfile(fullfile(codedir, f{1}), tmp);
end
tol = sprintf('''abstol'',%g,''reltol'',%g', C.tight_tol, C.tight_tol);
for f = {'msoAxon.m', 'TwoCpt.m'}
    p = fullfile(tmp, f{1}); txt = fileread(p);
    txt = regexprep(txt, '''abstol'',[0-9.e-]+,''reltol'',[0-9.e-]+', tol);
    fid = fopen(p, 'w'); fprintf(fid, '%s', txt); fclose(fid);
end
S.tight_tol = C.tight_tol; S.tight_copy = 'scratch copy, only abstol and reltol edited';
Syn.Exists = false; Syn.Diff = 1; n = 0;
for k = 1:numel(C.runs)
    c = C.runs(k);
    if ~c.accuracy, continue; end
    n = n + 1; a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
    for model = {'multi', 'two'}
        fn = ternary(strcmp(model{1}, 'multi'), @msoAxon, @TwoCpt);
        col = ternary(strcmp(model{1}, 'multi'), c.node, 2);
        r = struct('case', k);
        for kind = {'default', 'tight'}
            if strcmp(kind{1}, 'tight'), here = cd(tmp); else, here = cd(); end
            el = zeros(1, C.reps);
            for j = 1:C.reps, tic; [t, y] = fn(a{:}); el(j) = toc; end
            cd(here);
            r.(kind{1}) = struct('t', t, 'soma', y(:, 1), 'axon', y(:, col), 'seconds', el);
        end
        S.cases(n).(model{1}) = r;
    end
    fprintf('accuracy case %d\n', k);
end
rmdir(tmp, 's');
end

function S = part_speed(S, C)
Syn.Exists = false; Syn.Diff = 1;
c = C.runs(1);
tic; msoAxon(c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn);
S.first_call_s = toc;  % loading the files and Area.mat; MATLAB's own start-up is the workflow's
for k = 1:numel(C.runs)
    c = C.runs(k); el = zeros(C.reps, 2);
    for j = 1:C.reps
        a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
        tic; msoAxon(a{:}); el(j, 1) = toc;
        tic; TwoCpt(a{:}); el(j, 2) = toc;
    end
    S.runs(k) = struct('multi', el(:, 1), 'two', el(:, 2));
end
fprintf('single runs timed\n');
for n = [C.sweep_small, C.sweep_big]
    tic; [T1, T2] = BinarySearch('EPSGpair', n, 3, C.factor, C.sweep_max); e = toc;
    S.(sprintf('sweep%d', n)) = struct('seconds', e, 'multi', T1, 'two', T2);
    fprintf('sweep of %d: %.1f s\n', n, e);
end
S.cores_used = 1;  % the 2020 files are serial; they were not changed to use parfor
end

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end

function s = shell(cmd)
[~, s] = system(cmd); s = strtrim(s);
end

function mb = rss_mb()
% peak resident memory of this MATLAB process (Linux: VmHWM); NaN elsewhere
mb = NaN;
try
    m = regexp(fileread('/proc/self/status'), 'VmHWM:\s+(\d+)', 'tokens', 'once');
    mb = str2double(m{1}) / 1024;
catch
end
end
