function compare_msoaxon(part, outfile, codedir, round)
% COMPARE_MSOAXON  One part of the msoaxon / MATLAB comparison (issue #329).
%
%   compare_msoaxon('results'|'accuracy'|'speed'|'job', 'out.json', '/path/to/2020/files', 1)
%
% Calls the 2020 files in codedir UNCHANGED (msoAxon, TwoCpt, BinarySearch,
% Synaptic) and writes what they return to one JSON file. Only the accuracy
% part's tight-tolerance reference runs a scratch copy whose tolerance is
% edited, and it says so in the file. The job part runs the files once on one
% computational thread and once on all (maxNumCompThreads, MATLAB's own
% setting; the files are the same). Inputs come from cases.json, shared with
% compare_python.py. Each part is run alone, so a failure loses only that part.
if nargin < 4, round = 1; end
% Warnings stay on. A run that ode15s could not finish within its tolerances is
% an error here, and so is any run that stops before its end time (go, below).
warning('error', 'MATLAB:ode15s:IntegrationTolNotMet');
here = fileparts(mfilename('fullpath'));
C = jsondecode(fileread(fullfile(here, 'cases.json')));
x = dir(fullfile(codedir, 'msoAxon.m'));
if isempty(x), error('no msoAxon.m in %s', codedir); end
codedir = x(1).folder;  % absolute, as the checks of which file ran need
[od, on, oe] = fileparts(outfile);
if isempty(od), od = '.'; end
w = dir(od); outfile = fullfile(w(1).folder, [on oe]);
% Work in an empty folder, so that no model file in the current folder (the
% checkout's root holds them until 2.0.0) is preferred; the code folder goes
% first on the path, and every model file must resolve to it, as it will be
% called from here, before anything runs.
start = pwd; work = tempname; mkdir(work); cd(work);
back = onCleanup(@() cd(start));
addpath(codedir, '-begin');
verify_files(codedir);
tstart = tic;
S = struct('part', part, 'round', round, 'matlab', version('-release'), ...
    'computer', computer(), 'cpu', shell('grep -m1 "model name" /proc/cpuinfo | cut -d: -f2'), ...
    'cores', maxNumCompThreads, 'date', datestr(now, 'yyyy-mm-dd'), ...
    'matlabroot', matlabroot, 'toolboxes', toolboxes());
switch part
    case 'results', S = part_results(S, C);
    case 'accuracy', S = part_accuracy(S, C, codedir, work);
    case 'speed', S = part_speed(S, C);
    case 'job', S = part_job(S, C, round);
    otherwise, error('unknown part %s', part);
end
S.peak_rss_mb = rss_mb();
S.last_warning = lastwarn;
S.part_seconds = toc(tstart);
fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(S)); fclose(fid);
fprintf('%s done in %.1f s -> %s\n', part, S.part_seconds, outfile);
end

function S = part_results(S, C)
Syn.Exists = false; Syn.Diff = 1;
for k = 1:numel(C.runs)
    c = C.runs(k);
    [t, y] = go(@msoAxon, {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn});
    [t2, x] = go(@TwoCpt, {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn});
    S.traces(k) = struct('multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, c.node)), ...
        'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
    fprintf('trace %d/%d\n', k, numel(C.runs));
end
A = load('Area'); S.gkht_two = 0.1 / A.SA(1) * 1000;  % TwoCpt.m's own KHT [nS]
% resting potential and drift, no input
[t, y] = go(@msoAxon, {'step', 5, 15, 0, 3, 'active-full', C.rest_t_end, C.v0, 1, Syn});
[t2, x] = go(@TwoCpt, {'step', 5, 15, 0, 3, 'active-full', C.rest_t_end, C.v0, 1, Syn});
S.rest = struct('multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, 3)), ...
    'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
% rheobase: BinarySearch's step search, one point (a 10 ms step, rounded to 10 pA)
% model runs per threshold, from the profiler (the files cannot be edited to count)
[r1, r2, n] = counted('step', 1, 3, C.factor, 15000);
S.rheobase = struct('multi', r1, 'two', r2);
S.rheobase_runs = struct('multi', n(1), 'two', n(2));
[T1, T2, n] = counted('EPSGpair', C.sweep_small, 3, C.factor, C.sweep_max);
S.runs = struct('points', C.sweep_small, 'multi', n(1), 'two', n(2));
% BinarySearch's own inner runs cannot be checked for reaching their end time
% without changing the file. So the same inputs are run directly at each
% threshold found and just beside it (1 nS; 10 pA for the rheobase).
S.checked_runs = 0;
for i = 1:C.sweep_small
    for T = [T1(i) T2(i)]
        for amp = max(T + [-1 0 1], 0)
            a = {'EPSGpair', 5, 5 + (i - 1) / 25, amp, 3, 'active-full', C.t_end, C.v0, 1, Syn};
            go(@msoAxon, a); go(@TwoCpt, a); S.checked_runs = S.checked_runs + 2;
        end
    end
end
for T = [S.rheobase.multi S.rheobase.two]
    for amp = max(T + [-10 0 10], 0)
        a = {'step', 5, 15, amp, 3, 'active-full', C.t_end, C.v0, 1, Syn};
        go(@msoAxon, a); go(@TwoCpt, a); S.checked_runs = S.checked_runs + 2;
    end
end
% Synaptic.m: its noise is MATLAB's own generator, so save it for the Python side
Sy = struct('Exists', true, 'Diff', 1, 'tEnd', C.t_end, 'freq', C.synaptic.freq, ...
    'gE', C.synaptic.gE, 'VsynE', C.synaptic.VsynE, 'randomIn', C.synaptic.randomIn);
% A failure here is kept as text, and loses nothing of the above.
S.synaptic_error = '';
try
    [tS, gS] = Synaptic(Sy);
    [t, y] = go(@msoAxon, {'Synaptic', 5, 15, 0, C.synaptic.node, 'active-full', C.t_end, C.v0, 1, Sy});
    [t2, x] = go(@TwoCpt, {'Synaptic', 5, 15, 0, C.synaptic.node, 'active-full', C.t_end, C.v0, 1, Sy});
    S.synaptic = struct('noise_t', tS, 'noise_g', gS, ...
        'multi', struct('t', t, 'soma', y(:, 1), 'axon', y(:, C.synaptic.node)), ...
        'two', struct('t', t2, 'soma', x(:, 1), 'axon', x(:, 2)));
catch e
    S.synaptic_error = e.message;
end
end

function S = part_accuracy(S, C, codedir, work)
% The reference is a scratch copy of the files with ode15s's tolerance edited.
tmp = tempname; mkdir(tmp); [~, tmpleaf] = fileparts(tmp);
for f = [dir(fullfile(codedir, '*.m')); dir(fullfile(codedir, '*.mat'))]'
    copyfile(fullfile(codedir, f.name), tmp);  % all of them: nothing is called from elsewhere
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
    n = n + 1; S.cases(n).case = k; a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
    for model = {'multi', 'two'}
        name = ternary(strcmp(model{1}, 'multi'), 'msoAxon', 'TwoCpt');
        col = ternary(strcmp(model{1}, 'multi'), c.node, 2);
        r = struct();
        for kind = {'default', 'tight'}
            % the handle is made after the folder is chosen, and checked: the
            % tight run must call the scratch copy, the default the original
            if strcmp(kind{1}, 'tight'), here = cd(tmp); verify_files(tmp); else, here = cd(work); end
            fn = str2func(name);
            try, f = functions(fn).file; catch, f = which(name); end  % Octave has no .file
            if strcmp(kind{1}, 'tight') ~= ~isempty(strfind(f, tmpleaf)) || ...
                    (strcmp(kind{1}, 'default') && ~strncmp(f, codedir, numel(codedir)))
                cd(here); error('%s %s run would call %s', name, kind{1}, f);
            end
            go(fn, a);  % untimed: loads this file
            el = zeros(1, C.reps);
            for j = 1:C.reps, tic; [t, y] = go(fn, a); el(j) = toc; end
            cd(here);
            r.(kind{1}) = struct('t', t, 'soma', y(:, 1), 'axon', y(:, col), ...
                'seconds', el, 'file', f);
        end
        S.cases(n).(model{1}) = r;
    end
    fprintf('accuracy case %d\n', k);
end
% Also from the scratch copy, at the tight tolerance: the rest run, the
% rheobase, the Synaptic run and the sweep (the longest, so the last). A
% failure of one is kept as text, and loses neither the others nor the cases.
S.extra_error = '';
here = cd(tmp);
try
    verify_files(tmp);
    for model = {'multi', 'two'}
        name = ternary(strcmp(model{1}, 'multi'), 'msoAxon', 'TwoCpt');
        col = ternary(strcmp(model{1}, 'multi'), 3, 2);
        [t, y] = go(scratch_handle(name, tmpleaf), ...
            {'step', 5, 15, 0, 3, 'active-full', C.rest_t_end, C.v0, 1, Syn});
        S.tight_rest.(model{1}) = struct('t', t, 'soma', y(:, 1), 'axon', y(:, col));
    end
    fprintf('tight rest\n');
catch e
    S.extra_error = [S.extra_error 'rest: ' e.message '; '];
end
try
    [r1, r2] = BinarySearch('step', 1, 3, C.factor, 15000);
    S.tight_rheobase = struct('multi', r1, 'two', r2);
    fprintf('tight rheobase\n');
catch e
    S.extra_error = [S.extra_error 'rheobase: ' e.message '; '];
end
try
    Sy = struct('Exists', true, 'Diff', 1, 'tEnd', C.t_end, 'freq', C.synaptic.freq, ...
        'gE', C.synaptic.gE, 'VsynE', C.synaptic.VsynE, 'randomIn', C.synaptic.randomIn);
    for model = {'multi', 'two'}
        name = ternary(strcmp(model{1}, 'multi'), 'msoAxon', 'TwoCpt');
        col = ternary(strcmp(model{1}, 'multi'), C.synaptic.node, 2);
        [t, y] = go(scratch_handle(name, tmpleaf), ...
            {'Synaptic', 5, 15, 0, C.synaptic.node, 'active-full', C.t_end, C.v0, 1, Sy});
        S.tight_synaptic.(model{1}) = struct('t', t, 'soma', y(:, 1), 'axon', y(:, col));
    end
    fprintf('tight Synaptic\n');
catch e
    S.extra_error = [S.extra_error 'Synaptic: ' e.message '; '];
end
try
    [T1, T2, ~, f] = counted('EPSGpair', C.sweep_big, 3, C.factor, C.sweep_max);
    S.tight_sweep = struct('multi', T1, 'two', T2, 'file', f);
    fprintf('tight sweep\n');
catch e
    S.extra_error = [S.extra_error 'sweep: ' e.message '; '];
end
cd(here);
cd(work); rmdir(tmp, 's');
end

function S = part_speed(S, C)
Syn.Exists = false; Syn.Diff = 1;
c = C.runs(1); a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
tic; go(@msoAxon, a);
S.first_call_s = toc;  % loading the files and Area.mat; MATLAB's own start-up is the workflow's
go(@TwoCpt, a);  % untimed, as the first msoAxon call is apart
BinarySearch('EPSGpair', 1, 3, C.factor, C.sweep_max);  % untimed
for k = 1:numel(C.runs)
    c = C.runs(k); el = zeros(C.reps, 2);
    a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
    for j = 1:C.reps
        tic; go(@msoAxon, a); el(j, 1) = toc;
        tic; go(@TwoCpt, a); el(j, 2) = toc;
    end
    S.runs(k) = struct('multi', el(:, 1), 'two', el(:, 2));
end
fprintf('single runs timed\n');
for n = [C.sweep_small, C.sweep_big]
    tic; [T1, T2] = BinarySearch('EPSGpair', n, 3, C.factor, C.sweep_max); e = toc;
    S.(sprintf('sweep%d', n)) = struct('seconds', e, 'multi', T1, 'two', T2);
    fprintf('sweep of %d: %.1f s\n', n, e);
end
end

function S = part_job(S, C, round)
% A larger job: the sweep over more delays, on one computational thread and on
% as many as the machine has processors, in an order that changes with the
% round. MATLAB's own choice of threads is saved too (default_threads).
Syn.Exists = false; Syn.Diff = 1;
c = C.runs(1); a = {c.stim, c.start, c.stop, c.amp, c.node, 'active-full', C.t_end, C.v0, 1, Syn};
go(@msoAxon, a); go(@TwoCpt, a);  % untimed
BinarySearch('EPSGpair', 1, 3, C.factor, C.sweep_max);  % untimed
own_threads = maxNumCompThreads;
back = onCleanup(@() maxNumCompThreads(own_threads));
[~, txt] = system('nproc'); n = str2double(strtrim(txt));
if isnan(n) || n < 1, n = own_threads; end
S.default_threads = own_threads; S.processors = n;
order = {'one', 'all'};
if mod(round, 2) == 0, order = fliplr(order); end
S.points = C.sweep_job; S.order = strjoin(order, ', ');
for o = order
    % a number MATLAB refuses leaves its own; what it then uses is saved
    try
        if strcmp(o{1}, 'one'), maxNumCompThreads(1); else, maxNumCompThreads(n); end
    catch
    end
    used = maxNumCompThreads;
    tic; [T1, T2] = BinarySearch('EPSGpair', C.sweep_job, 3, C.factor, C.sweep_max); e = toc;
    S.(o{1}) = struct('seconds', e, 'threads', used, 'multi', T1, 'two', T2);
    fprintf('job of %d on %d thread(s): %.1f s\n', C.sweep_job, used, e);
end
end

function [T1, T2, n, f] = counted(varargin)
% BinarySearch under the profiler: n = the calls of msoAxon and of TwoCpt, and
% f = the msoAxon file that ran. NaN and '' where the profiler cannot say.
n = [NaN NaN]; f = '';
try, profile('on'); catch, end
[T1, T2] = BinarySearch(varargin{:});
try
    profile('off'); p = profile('info'); ft = p.FunctionTable;
    k1 = strcmp({ft.FunctionName}, 'msoAxon'); k2 = strcmp({ft.FunctionName}, 'TwoCpt');
    if any(k1) && any(k2)
        n = [sum([ft(k1).NumCalls]) sum([ft(k2).NumCalls])];
        f = ft(find(k1, 1)).FileName;
    end
catch
end
end

function fn = scratch_handle(name, leaf)
% A handle made in the current folder, which must be the scratch copy's.
fn = str2func(name);
try, f = functions(fn).file; catch, f = which(name); end
if isempty(strfind(f, leaf))
    error('%s would call %s, not the scratch copy', name, f);
end
end

function s = toolboxes()
% The products this MATLAB has, as one line; '' if it cannot say.
s = '';
try, v = ver; s = strjoin({v.Name}, ', '); catch, end
end

function [t, y] = go(fn, a)
% One run; it is an error if it stopped before its end time.
[t, y] = fn(a{:});
if t(end) < a{7} - 1e-9
    error('%s stopped at t = %g of %g ms', func2str(fn), t(end), a{7});
end
end

function verify_files(folder)
% Every model file, called by its name from the current folder, must be the
% file in `folder`: an error otherwise.
for f = [dir(fullfile(folder, '*.m')); dir(fullfile(folder, '*.mat'))]'
    [~, name, ext] = fileparts(f.name);
    if strcmp(ext, '.m'), w = which(name); else, w = which(f.name); end
    if ~strcmp(fileparts(w), folder)
        error('%s would be called from %s, not from %s', f.name, w, folder);
    end
end
end

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end

function s = shell(cmd)
[~, s] = system(cmd); s = strtrim(s);
end

function mb = rss_mb()
% peak resident memory of this MATLAB process in MiB (Linux: VmHWM, kB/1024);
% NaN elsewhere
mb = NaN;
try
    m = regexp(fileread('/proc/self/status'), 'VmHWM:\s+(\d+)', 'tokens', 'once');
    mb = str2double(m{1}) / 1024;
catch
end
end
